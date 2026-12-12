"""M2 - Baseline fingerprint: statistics of the TRAIN split, used as the drift reference.

Only the train split is used (never the full dataset), so validation and test data can
never leak into the reference distribution. Prediction-level baselines are produced by
training (see ``training.py``) because they depend on a specific model.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.config import get_app_config, get_settings
from app.db.enums import TaskType
from app.db.models import Baseline, Dataset
from app.services.ingestion import load_column_kinds, load_dataset_frame
from app.services.preprocessing import (
    FeatureSchema,
    LeakageReport,
    SplitData,
    detect_leakage,
    encode_target,
    prepare_split,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)

N_BINS = 10
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
MAX_CATEGORIES = 200
MAX_CORRELATION_COLUMNS = 50
SCHEMA_VERSION = 1


class BaselineError(RuntimeError):
    """Baseline could not be created (missing dataset or no usable features)."""


def bin_edges_from(values: np.ndarray) -> np.ndarray:
    """Inner quantile edges (N_BINS - 1 values, duplicates removed) learned from baseline data."""
    cuts = np.linspace(0.0, 1.0, N_BINS + 1)[1:-1]
    return np.unique(np.quantile(values, cuts))


def bin_proportions(values: np.ndarray, inner_edges: np.ndarray) -> np.ndarray:
    """Share of values in each bin defined by ``inner_edges``. NaN values are ignored.

    Works for any array (train values, live values, predicted probabilities).
    """
    clean = np.asarray(values, dtype=float)
    clean = clean[~np.isnan(clean)]
    n_bins = len(inner_edges) + 1
    if clean.size == 0:
        return np.zeros(n_bins)
    indexes = np.searchsorted(inner_edges, clean, side="right")
    counts = np.bincount(indexes, minlength=n_bins)
    return counts / clean.size


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy types and NaN/inf into plain JSON values."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    return obj


def _numeric_summary(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    clean = values[~np.isnan(values)]
    if clean.size == 0:
        return {"empty": True}
    return {
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=0)),
        "min": float(clean.min()),
        "max": float(clean.max()),
        "quantiles": {str(q): float(np.quantile(clean, q)) for q in QUANTILES},
    }


def _numeric_stats(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    missing_pct = round(100.0 * float(np.isnan(values).mean()), 4) if values.size else 100.0
    summary = _numeric_summary(series)
    if summary.get("empty"):
        return {"missing_pct": missing_pct, "empty": True}
    clean = values[~np.isnan(values)]
    edges = bin_edges_from(clean)
    return {
        "missing_pct": missing_pct,
        **summary,
        "bin_edges": [float(e) for e in edges],
        "bin_proportions": [float(p) for p in bin_proportions(clean, edges)],
    }


def _categorical_stats(series: pd.Series) -> dict[str, Any]:
    values = series.dropna().astype(str)
    total = len(series)
    missing_pct = round(100.0 * (1.0 - len(values) / total), 4) if total else 100.0
    if values.empty:
        return {
            "missing_pct": missing_pct,
            "categories": [],
            "proportions": {},
            "other_share": 0.0,
            "unknown_share": 0.0,
        }
    shares = values.value_counts(normalize=True).head(MAX_CATEGORIES)
    return {
        "missing_pct": missing_pct,
        "categories": [str(k) for k in shares.index],
        "proportions": {str(k): float(v) for k, v in shares.items()},
        "other_share": float(max(0.0, 1.0 - shares.sum())),
        "unknown_share": 0.0,  # by definition, the baseline has no unseen categories
    }


def build_baseline_payload(
    split: SplitData,
    schema: FeatureSchema,
    task: TaskType,
    label_mapping: dict[str, int] | None,
    *,
    dropped: dict[str, str],
    warnings: list[str],
) -> dict[str, Any]:
    """Compute the full fingerprint from the TRAIN part of ``split`` only."""
    X = split.X_train
    features: dict[str, Any] = {}
    for col in schema.numeric:
        features[col] = {"kind": "numeric", **_numeric_stats(X[col])}
    for col in schema.categorical:
        features[col] = {"kind": "categorical", **_categorical_stats(X[col])}

    if task is TaskType.REGRESSION:
        target: dict[str, Any] = {
            "type": "regression",
            **_numeric_summary(pd.Series(split.y_train)),
        }
    else:
        inverse = {index: label for label, index in (label_mapping or {}).items()}
        shares = pd.Series(split.y_train).value_counts(normalize=True)
        target = {
            "type": "classification",
            "class_proportions": {inverse[int(k)]: float(v) for k, v in shares.items()},
        }

    corr_cols = list(schema.numeric[:MAX_CORRELATION_COLUMNS])
    correlation: dict[str, Any] = {}
    if corr_cols:
        matrix = X[corr_cols].corr()
        correlation = {
            name: {other: (round(float(v), 4) if pd.notna(v) else None) for other, v in row.items()}
            for name, row in matrix.iterrows()
        }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "task_type": task.value,
        "split": split.sizes,
        "stratified": split.stratified,
        "label_mapping": label_mapping,
        "dropped_columns": dropped,
        "leakage_warnings": warnings,
        "features": features,
        "target": target,
        "correlation": correlation,
    }
    return _jsonable(payload)


def create_dataset_baseline(db: Session, dataset_id: int) -> Baseline:
    """Build and store the baseline for a dataset (DB row + JSON file).

    The split is recomputed with the same config and seed as training, so the baseline
    describes exactly the rows the models were trained on.
    """
    cfg = get_app_config()
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise BaselineError(f"Dataset {dataset_id} not found.")
    task = TaskType(dataset.task_type)
    frame = load_dataset_frame(dataset)
    leakage: LeakageReport = detect_leakage(frame, dataset.target, load_column_kinds(dataset), task)
    if not leakage.features.columns:
        raise BaselineError("No usable feature columns remain after leakage checks.")
    y, label_mapping = encode_target(frame[dataset.target], task)
    split = prepare_split(frame, leakage.features, y, task, cfg.split, cfg.random_state)
    payload = build_baseline_payload(
        split,
        leakage.features,
        task,
        label_mapping,
        dropped=leakage.dropped,
        warnings=leakage.warnings,
    )
    baseline = Baseline(dataset_id=dataset.id, stats_json=payload)
    db.add(baseline)
    db.flush()

    settings = get_settings()
    settings.baselines_dir.mkdir(parents=True, exist_ok=True)
    path = settings.baselines_dir / f"{dataset.id}.json"
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    logger.info("Baseline created", extra={"dataset_id": dataset.id, "file": str(path)})
    return baseline
