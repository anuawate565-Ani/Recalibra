"""M7 - Drift engine: data drift (PSI, KS, chi-square), prediction drift, performance drift.

Math follows blueprint Section 10:
* PSI = SUM_i (Actual%_i - Expected%_i) * ln(Actual%_i / Expected%_i), 10 quantile bins
  from the baseline, zero proportions replaced by 0.0001 before the log.
* KS: scipy.stats.ks_2samp(train_sample, live_sample); p < alpha is a drift signal.
* Categorical: PSI over category shares (+ an "other" bucket for unseen categories),
  unseen share, and a chi-square goodness-of-fit p-value.
* Performance: ROC-AUC drop (baseline minus current) or RMSE relative increase.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import chisquare, ks_2samp
from sklearn.metrics import roc_auc_score
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_app_config
from app.db.models import DriftReport, PredictionLog
from app.services.baseline import bin_proportions
from app.services.features import build_feature_frame, feature_importance_by_raw
from app.services.health import (
    build_alert_candidates,
    effective_weights,
    health_score,
    penalty,
    persist_alerts,
    status_for,
)
from app.services.reference import latest_baseline_payload, load_reference_train
from app.services.serving import load_context
from app.utils.logger import get_logger

logger = get_logger(__name__)

PSI_ZERO_FIX = 0.0001
MIN_WINDOW_ROWS = 30
OTHER_BUCKET = "__other__"


class DriftError(RuntimeError):
    """A drift check cannot run yet (no baseline, too few predictions, ...)."""


def psi(expected: Sequence[float], actual: Sequence[float]) -> float:
    """Population Stability Index with the blueprint zero fix."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    if e.shape != a.shape:
        raise DriftError("PSI needs expected and actual bins of the same length.")
    e = np.where(e == 0.0, PSI_ZERO_FIX, e)
    a = np.where(a == 0.0, PSI_ZERO_FIX, a)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_status(value: float | None, warning: float, critical: float) -> str:
    """Stable / moderate / significant label for a PSI value."""
    if value is None:
        return "unknown"
    if value < warning:
        return "stable"
    if value < critical:
        return "moderate"
    return "significant"


def _clean_numeric(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[~np.isnan(array)]


def numeric_psi(
    expected_props: Sequence[float], inner_edges: Sequence[float], values: Any
) -> float | None:
    """PSI of a numeric feature against the baseline's quantile bins."""
    clean = _clean_numeric(values)
    if clean.size == 0:
        return None
    actual = bin_proportions(clean, np.asarray(inner_edges, dtype=float))
    return psi(expected_props, actual)


def prediction_psi(edges: Sequence[float], props: Sequence[float], scores: Any) -> float | None:
    """PSI of predicted scores against the validation distribution stored with the model."""
    clean = _clean_numeric(scores)
    if clean.size == 0:
        return None
    return psi(props, bin_proportions(clean, np.asarray(edges, dtype=float)))


def ks_test(reference: Any, live: Any) -> tuple[float | None, float | None]:
    """Two-sample KS statistic and p-value (scipy)."""
    ref = _clean_numeric(reference)
    liv = _clean_numeric(live)
    if ref.size < 2 or liv.size < 2:
        return None, None
    result = ks_2samp(ref, liv)
    return float(result.statistic), float(result.pvalue)


def _category_vectors(
    expected_props: Mapping[str, float], other_share: float, values: Sequence[Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Expected shares, actual shares, observed counts and unseen share (categorical)."""
    observed_values = [
        str(v) for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))
    ]
    if not observed_values:
        return None
    keys = list(expected_props)
    counts = dict.fromkeys(keys, 0)
    other = 0
    for value in observed_values:
        if value in counts:
            counts[value] += 1
        else:
            other += 1
    total = len(observed_values)
    expected = np.array([expected_props[k] for k in keys] + [other_share], dtype=float)
    observed = np.array([counts[k] for k in keys] + [other], dtype=float)
    actual = observed / total
    return expected, actual, observed, other / total


def categorical_psi(
    expected_props: Mapping[str, float], other_share: float, values: Sequence[Any]
) -> tuple[float | None, float]:
    """(PSI, unseen share) for a categorical feature."""
    vectors = _category_vectors(expected_props, other_share, values)
    if vectors is None:
        return None, 0.0
    expected, actual, _, unseen = vectors
    return psi(expected, actual), unseen


def chi_square_p_value(
    expected_props: Mapping[str, float], other_share: float, values: Sequence[Any]
) -> float | None:
    """Chi-square goodness-of-fit p-value.

    Categories unseen in training are excluded here; they are reported as the unseen share.
    """
    vectors = _category_vectors(expected_props, other_share, values)
    if vectors is None:
        return None
    expected, _, observed, _ = vectors
    total = observed.sum()
    expected_counts = expected * total
    mask = expected_counts > 0
    if mask.sum() < 2:
        return None
    exp = expected_counts[mask]
    obs = observed[mask]
    exp = exp * (obs.sum() / exp.sum())
    return float(chisquare(obs, exp).pvalue)


def performance_metric(metric_name: str, y_true: Any, scores: Any) -> float | None:
    """ROC-AUC (binary) or RMSE on labeled rows. None when it cannot be computed."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    if metric_name == "roc_auc":
        if len(np.unique(y)) < 2:
            return None
        return float(roc_auc_score(y.astype(int), s))
    if metric_name == "rmse":
        return float(np.sqrt(np.mean((y - s) ** 2)))
    return None


def performance_drop(metric_name: str, baseline: float, current: float) -> float:
    """Degradation as a non-negative number: AUC points lost, or relative RMSE increase."""
    if metric_name == "rmse":
        drop = (current - baseline) / baseline if baseline > 0 else 0.0
    else:
        drop = baseline - current
    return max(0.0, float(drop))


def _live_scores(rows: Sequence[PredictionLog]) -> np.ndarray:
    return np.array(
        [r.probability if r.probability is not None else r.prediction for r in rows],
        dtype=float,
    )


def run_drift_check(
    db: Session, model_version_id: int, *, window_size: int | None = None
) -> DriftReport:
    """Run one drift check on the latest predictions and store the report.

    Steps: window -> per-feature PSI/KS/chi-square -> prediction PSI -> performance (if
    labels exist) -> penalties -> health score -> status -> alerts (de-duplicated).
    """
    cfg = get_app_config()
    drift_cfg = cfg.drift
    window = window_size or drift_cfg.window_size
    ctx = load_context(db, model_version_id)
    mv = ctx.model_version
    baseline = latest_baseline_payload(db, ctx.dataset.id)
    if baseline is None:
        raise DriftError("No baseline for this dataset yet. Create a baseline first.")

    rows = list(
        db.scalars(
            select(PredictionLog)
            .where(PredictionLog.model_version == mv.id)
            .order_by(PredictionLog.created_at.desc(), PredictionLog.id.desc())
            .limit(window)
        ).all()
    )
    if len(rows) < MIN_WINDOW_ROWS:
        raise DriftError(
            f"Need at least {MIN_WINDOW_ROWS} predictions in the window; found {len(rows)}."
        )
    rows.reverse()
    live, _ = build_feature_frame([r.input_json for r in rows], ctx.schema)
    reference = load_reference_train(ctx.dataset, ctx.schema, ctx.task)

    notes: list[str] = []
    psi_map: dict[str, float | None] = {}
    ks_map: dict[str, dict[str, Any]] = {}
    cat_map: dict[str, dict[str, Any]] = {}

    for col in ctx.schema.numeric:
        stats = baseline["features"].get(col, {})
        if not stats or stats.get("empty") or "bin_edges" not in stats:
            notes.append(f"No training statistics for '{col}'; skipped.")
            psi_map[col] = None
            continue
        values = live[col].to_numpy(dtype=float)
        psi_map[col] = numeric_psi(stats["bin_proportions"], stats["bin_edges"], values)
        stat, p_value = ks_test(reference.X[col].to_numpy(dtype=float), values)
        ks_map[col] = {
            "statistic": stat,
            "p_value": p_value,
            "drift": bool(p_value is not None and p_value < drift_cfg.ks_alpha),
        }

    for col in ctx.schema.categorical:
        stats = baseline["features"].get(col, {})
        if not stats or not stats.get("proportions"):
            notes.append(f"No training statistics for '{col}'; skipped.")
            psi_map[col] = None
            continue
        other = float(stats.get("other_share", 0.0))
        values_list = live[col].tolist()
        value_psi, unseen = categorical_psi(stats["proportions"], other, values_list)
        psi_map[col] = value_psi
        cat_map[col] = {
            "unseen_share": unseen,
            "chi2_p_value": chi_square_p_value(stats["proportions"], other, values_list),
            "unseen_warning": unseen > drift_cfg.unseen_category_warning,
        }

    feature_status = {
        col: psi_status(value, drift_cfg.psi_warning, drift_cfg.psi_critical)
        for col, value in psi_map.items()
    }

    importance = feature_importance_by_raw(ctx.pipeline, ctx.schema)
    ranked = sorted(importance, key=lambda c: importance[c], reverse=True)
    top = ranked[: drift_cfg.top_n_features]
    top_psis = [psi_map[c] for c in top if psi_map.get(c) is not None]
    mean_top_psi = float(np.mean(top_psis)) if top_psis else 0.0
    data_p = penalty(mean_top_psi, drift_cfg.psi_critical)

    pred_baseline = mv.metrics_json.get("pred_baseline")
    pred_psi: float | None = None
    if pred_baseline:
        pred_psi = prediction_psi(
            pred_baseline["bin_edges"], pred_baseline["bin_proportions"], _live_scores(rows)
        )
    else:
        notes.append("No prediction baseline stored for this model version.")
    pred_p = penalty(pred_psi or 0.0, drift_cfg.psi_critical)

    labeled = [r for r in rows if r.ground_truth is not None]
    perf_metric: float | None = None
    perf_drop: float | None = None
    if len(labeled) >= MIN_WINDOW_ROWS:
        y_true = np.array([r.ground_truth for r in labeled], dtype=float)
        perf_metric = performance_metric(mv.metric_name, y_true, _live_scores(labeled))
        if perf_metric is None:
            notes.append(f"Performance drift not computed for metric '{mv.metric_name}'.")
        else:
            perf_drop = performance_drop(mv.metric_name, float(mv.test_score), perf_metric)
    else:
        notes.append(f"Only {len(labeled)} labeled rows; performance drift skipped.")
    perf_available = perf_drop is not None
    perf_p = penalty(perf_drop or 0.0, drift_cfg.perf_critical)

    score = health_score(data_p, pred_p, perf_p, cfg.health.weights, perf_available)
    status = status_for(score, cfg.health.critical_below, cfg.health.warning_below)
    w_data, w_pred, w_perf = effective_weights(cfg.health.weights, perf_available)

    report = DriftReport(
        model_version=mv.id,
        window_start=rows[0].created_at,
        window_end=rows[-1].created_at,
        n_rows=len(rows),
        n_labeled=len(labeled),
        psi_json=psi_map,
        ks_json=ks_map,
        details_json={
            "feature_status": feature_status,
            "categorical": cat_map,
            "top_features": top,
            "importance": importance,
            "mean_top_psi": mean_top_psi,
            "perf_metric_name": mv.metric_name,
            "perf_available": perf_available,
            "effective_weights": {"data": w_data, "prediction": w_pred, "performance": w_perf},
            "notes": notes,
        },
        pred_psi=pred_psi,
        perf_metric=perf_metric,
        perf_drop=perf_drop,
        data_penalty=data_p,
        pred_penalty=pred_p,
        perf_penalty=perf_p,
        health_score=score,
        status=status.value,
    )
    db.add(report)
    db.flush()

    candidates = build_alert_candidates(
        model_version_id=mv.id,
        score=score,
        feature_psi=psi_map,
        perf_drop=perf_drop,
        unseen_shares={c: v["unseen_share"] for c, v in cat_map.items()},
        critical_below=cfg.health.critical_below,
        psi_critical=drift_cfg.psi_critical,
        perf_critical=drift_cfg.perf_critical,
        unseen_warning=drift_cfg.unseen_category_warning,
    )
    persist_alerts(db, candidates, dedupe_window_hours=cfg.alerts.dedupe_window_hours)
    db.commit()
    logger.info(
        "Drift check finished",
        extra={"model_version": mv.id, "health": score, "status": status.value, "rows": len(rows)},
    )
    return report
