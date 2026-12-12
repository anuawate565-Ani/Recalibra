"""M9 - Retrain and champion/challenger: holdout comparison, promotion gates, rollback.

Flow (blueprint M9):
1. Labeled feedback rows (predictions with ground truth) are split by time:
   the earliest 80% join the training data, the latest 20% become the HOLDOUT.
2. The challenger (same algorithm as the champion, fewer Optuna trials) is trained on
   original train+val plus the earlier feedback rows.
3. Champion and challenger are scored on the SAME holdout.
4. Gates: improvement >= min_improvement AND p95 latency < limit AND size < limit.
5. If the gates pass, the decision is ``pending_confirmation``. Promotion needs an explicit
   confirm=True. Promotion archives the old champion (tag ``archived``), never deletes it.
6. Rollback restores the previously superseded champion.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import RetrainConfig, get_app_config, get_settings
from app.db.enums import ExperimentStatus, ModelTag, RetrainDecision, RetrainStatus, TaskType
from app.db.models import Experiment, ModelVersion, PredictionLog, RetrainJob
from app.services.features import build_feature_frame
from app.services.ingestion import load_dataset_frame
from app.services.preprocessing import (
    SplitData,
    build_preprocessor,
    encode_target,
    high_cardinality_columns,
    prepare_split,
)
from app.services.registry import (
    configure_mlflow,
    current_git_commit,
    log_candidate_run,
    register_model_version,
    set_registry_tag,
)
from app.services.serving import ModelNotFoundError, get_current_champion, load_context
from app.services.training import ResolvedOptions, train_candidate
from app.utils.logger import get_logger

logger = get_logger(__name__)

MIN_LABELED_ROWS = 50
ARCHIVE_SUPERSEDED = "superseded"
ARCHIVE_ROLLED_BACK = "rolled_back"


class RetrainError(RuntimeError):
    """A retrain, promotion or rollback step is not allowed. Safe to show to users."""


@dataclass(frozen=True)
class GateResult:
    """Outcome of the promotion gates."""

    passed: bool
    improvement: float
    reasons: list[str]


def time_split(n_rows: int, holdout_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Index arrays for a time-ordered split: earliest rows train, latest rows hold out."""
    n_holdout = max(1, int(round(n_rows * holdout_fraction)))
    cut = n_rows - n_holdout
    return np.arange(cut), np.arange(cut, n_rows)


def evaluate_gates(
    *,
    metric_name: str,
    champion_metric: float,
    challenger_metric: float,
    p95_latency_ms: float,
    size_mb: float,
    cfg: RetrainConfig,
) -> GateResult:
    """Promotion rule. For ROC-AUC the improvement is absolute; for RMSE it is relative."""
    if metric_name == "rmse":
        improvement = (
            (champion_metric - challenger_metric) / champion_metric if champion_metric > 0 else 0.0
        )
    else:
        improvement = challenger_metric - champion_metric
    reasons: list[str] = []
    if improvement < cfg.min_improvement:
        reasons.append(f"improvement {improvement:.4f} is below the required {cfg.min_improvement}")
    if p95_latency_ms >= cfg.max_p95_latency_ms:
        reasons.append(
            f"p95 latency {p95_latency_ms:.2f} ms is not below {cfg.max_p95_latency_ms} ms"
        )
    if size_mb >= cfg.max_model_size_mb:
        reasons.append(f"model size {size_mb:.2f} MB is not below {cfg.max_model_size_mb} MB")
    return GateResult(passed=not reasons, improvement=float(improvement), reasons=reasons)


def holdout_metric(
    pipeline: Any, X: pd.DataFrame, y: np.ndarray, task: TaskType, metric_name: str
) -> float:
    """Metric on the holdout: ROC-AUC for binary classification, RMSE for regression."""
    if task is TaskType.CLASSIFICATION:
        if metric_name != "roc_auc":
            raise RetrainError("Retrain currently supports binary classification and regression.")
        proba = pipeline.predict_proba(X)
        return float(roc_auc_score(y.astype(int), proba[:, 1]))
    pred = np.asarray(pipeline.predict(X), dtype=float)
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def _fail(job: RetrainJob, db: Session, message: str) -> RetrainJob:
    job.status = RetrainStatus.FAILED.value
    job.error_message = message[:2000]
    job.finished_at = datetime.now(UTC)
    db.commit()
    logger.warning("Retrain failed", extra={"job_id": job.id, "reason": message})
    return job


def run_retrain(db: Session, champion_version_id: int, reason: str = "manual") -> RetrainJob:
    """Train a challenger from the current champion's algorithm and compare on the holdout.

    Returns the RetrainJob. Expected problems (too little feedback, single-class holdout)
    are stored as a ``failed`` job with a readable message instead of raising.
    """
    cfg = get_app_config()
    settings = get_settings()
    champion = db.get(ModelVersion, champion_version_id)
    if champion is None:
        raise ModelNotFoundError(f"Model version {champion_version_id} not found.")
    if champion.tag != ModelTag.CHAMPION.value:
        raise RetrainError("Retrain starts from the current champion only.")

    job = RetrainJob(
        reason=reason[:255], status=RetrainStatus.RUNNING.value, champion_version=champion.id
    )
    db.add(job)
    db.commit()

    try:
        ctx = load_context(db, champion.id)
        if ctx.task is TaskType.CLASSIFICATION and len(ctx.label_mapping or {}) > 2:
            return _fail(
                job, db, "Retrain currently supports binary classification and regression."
            )

        feedback = list(
            db.scalars(
                select(PredictionLog)
                .where(
                    PredictionLog.model_version == champion.id,
                    PredictionLog.ground_truth.is_not(None),
                )
                .order_by(PredictionLog.created_at, PredictionLog.id)
            ).all()
        )
        if len(feedback) < MIN_LABELED_ROWS:
            return _fail(
                job,
                db,
                f"Need at least {MIN_LABELED_ROWS} labeled predictions; found {len(feedback)}.",
            )

        fb_frame, _ = build_feature_frame([r.input_json for r in feedback], ctx.schema)
        fb_y = np.array([r.ground_truth for r in feedback], dtype=float)
        if ctx.task is TaskType.CLASSIFICATION:
            fb_y = fb_y.astype(int)
        train_idx, hold_idx = time_split(len(feedback), cfg.retrain.holdout_fraction)
        if ctx.task is TaskType.CLASSIFICATION and len(np.unique(fb_y[hold_idx])) < 2:
            return _fail(job, db, "The holdout has only one class; collect more varied feedback.")

        frame = load_dataset_frame(ctx.dataset)
        y_all, _ = encode_target(frame[ctx.dataset.target], ctx.task)
        base = prepare_split(frame, ctx.schema, y_all, ctx.task, cfg.split, cfg.random_state)
        new_split = SplitData(
            X_train=pd.concat([base.X_train, fb_frame.iloc[train_idx]], ignore_index=True),
            X_val=base.X_val,
            X_test=fb_frame.iloc[hold_idx].reset_index(drop=True),
            y_train=np.concatenate([base.y_train, fb_y[train_idx]]),
            y_val=base.y_val,
            y_test=fb_y[hold_idx],
            stratified=False,
        )
        metric_name = champion.metric_name
        n_classes = len(ctx.label_mapping or {}) if ctx.label_mapping else 0
        champion_metric = holdout_metric(
            ctx.pipeline, new_split.X_test, new_split.y_test, ctx.task, metric_name
        )

        options = ResolvedOptions(
            models=(champion.algo,),
            cv_folds=cfg.cv_folds,
            tuning_enabled=cfg.tuning.enabled,
            trials=cfg.tuning.trials_retrain,
            timeout_sec=cfg.tuning.timeout_sec,
        )
        preprocessor = build_preprocessor(
            ctx.schema, high_cardinality_columns(new_split.X_train, ctx.schema.categorical)
        )
        candidate = train_candidate(
            algo=champion.algo,
            task=ctx.task,
            preprocessor=preprocessor,
            split=new_split,
            options=options,
            n_classes=n_classes,
            random_state=cfg.random_state,
            plots_dir=settings.plots_dir / f"retrain_{job.id}",
            prefix=f"retrain_{champion.algo}",
        )
        gate = evaluate_gates(
            metric_name=metric_name,
            champion_metric=champion_metric,
            challenger_metric=candidate.test_metric,
            p95_latency_ms=candidate.latency_p95_ms,
            size_mb=candidate.size_kb / 1024.0,
            cfg=cfg.retrain,
        )
        decision = RetrainDecision.PENDING_CONFIRMATION if gate.passed else RetrainDecision.REJECTED

        now = datetime.now(UTC)
        experiment = Experiment(
            dataset_id=ctx.dataset.id,
            status=ExperimentStatus.DONE.value,
            progress=1.0,
            config_json={"retrain_job_id": job.id, "retrain_of": champion.id, "reason": reason},
            finished_at=now,
        )
        db.add(experiment)
        db.flush()

        configure_mlflow()
        run_id, model_uri = log_candidate_run(
            run_name=f"retrain{job.id}-{champion.algo}",
            pipeline=candidate.pipeline,
            params=candidate.best_params,
            metrics={
                "cv_mean": candidate.cv_mean,
                "holdout_metric": candidate.test_metric,
                "latency_p95_ms": candidate.latency_p95_ms,
                "size_kb": candidate.size_kb,
            },
            tags={"algo": champion.algo, "retrain_job": job.id, "recalibra_tag": "challenger"},
            artifact_paths=candidate.plot_paths,
        )
        version = register_model_version(model_uri, champion.registered_name)
        set_registry_tag(champion.registered_name, version, ModelTag.CHALLENGER.value)

        lineage = {
            **champion.lineage_json,
            "retrain_job_id": job.id,
            "parent_version_id": champion.id,
            "git_commit": current_git_commit(),
            "holdout": {
                "source": "feedback_time_split",
                "rows": int(len(hold_idx)),
                "train_feedback_rows": int(len(train_idx)),
            },
        }
        challenger = ModelVersion(
            experiment_id=experiment.id,
            registered_name=champion.registered_name,
            algo=champion.algo,
            version=version,
            mlflow_run_id=run_id,
            metric_name=metric_name,
            cv_mean=candidate.cv_mean,
            cv_std=candidate.cv_std,
            test_score=candidate.test_metric,
            latency_ms=candidate.latency_ms,
            size_kb=candidate.size_kb,
            train_time_sec=candidate.train_time_sec,
            params_json=candidate.best_params,
            metrics_json={
                "holdout": candidate.test_metrics,
                "pred_baseline": candidate.pred_reference,
                "latency_p95_ms": candidate.latency_p95_ms,
            },
            lineage_json=lineage,
            tag=ModelTag.CHALLENGER.value,
        )
        db.add(challenger)
        db.flush()

        job.challenger_version = challenger.id
        job.decision = decision.value
        job.report_json = {
            "metric_name": metric_name,
            "holdout_rows": int(len(hold_idx)),
            "champion": {"version_id": champion.id, "holdout_metric": champion_metric},
            "challenger": {
                "version_id": challenger.id,
                "holdout_metric": candidate.test_metric,
                "p95_latency_ms": candidate.latency_p95_ms,
                "size_mb": candidate.size_kb / 1024.0,
            },
            "gates": {
                "passed": gate.passed,
                "improvement": gate.improvement,
                "reasons": gate.reasons,
                "min_improvement": cfg.retrain.min_improvement,
                "max_p95_latency_ms": cfg.retrain.max_p95_latency_ms,
                "max_model_size_mb": cfg.retrain.max_model_size_mb,
            },
        }
        job.status = RetrainStatus.DONE.value
        job.finished_at = now
        db.commit()
        logger.info("Retrain finished", extra={"job_id": job.id, "decision": decision.value})
        return job
    except RetrainError:
        raise
    except Exception as exc:
        db.rollback()
        failed = db.get(RetrainJob, job.id)
        if failed is not None:
            _fail(failed, db, f"Unexpected error: {exc}")
        logger.exception("Retrain crashed", extra={"job_id": job.id})
        raise RetrainError(f"Retrain failed: {exc}") from exc


def promote(db: Session, challenger_version_id: int, *, confirm: bool) -> ModelVersion:
    """Make a gate-passed challenger the champion. Requires an explicit confirm=True."""
    if not confirm:
        raise RetrainError("Promotion needs confirm=true. Review the retrain report first.")
    challenger = db.get(ModelVersion, challenger_version_id)
    if challenger is None:
        raise ModelNotFoundError(f"Model version {challenger_version_id} not found.")
    if challenger.tag != ModelTag.CHALLENGER.value:
        raise RetrainError("Only a challenger can be promoted.")
    job = db.scalar(
        select(RetrainJob)
        .where(
            RetrainJob.challenger_version == challenger.id,
            RetrainJob.decision == RetrainDecision.PENDING_CONFIRMATION.value,
        )
        .order_by(RetrainJob.id.desc())
        .limit(1)
    )
    if job is None:
        raise RetrainError("This challenger has no pending gate-passed retrain decision.")

    now = datetime.now(UTC)
    current = db.scalar(
        select(ModelVersion)
        .where(
            ModelVersion.registered_name == challenger.registered_name,
            ModelVersion.tag == ModelTag.CHAMPION.value,
        )
        .limit(1)
    )
    if current is not None:
        current.tag = ModelTag.ARCHIVED.value
        current.archived_at = now
        current.lineage_json = {**current.lineage_json, "archived_reason": ARCHIVE_SUPERSEDED}
        db.flush()  # the old champion must be archived before the new one is tagged
    challenger.tag = ModelTag.CHAMPION.value
    challenger.promoted_at = now
    job.decision = RetrainDecision.PROMOTED.value
    db.commit()

    configure_mlflow()
    if current is not None:
        set_registry_tag(current.registered_name, current.version, ModelTag.ARCHIVED.value)
    set_registry_tag(challenger.registered_name, challenger.version, ModelTag.CHAMPION.value)
    logger.info("Challenger promoted", extra={"version_id": challenger.id})
    return challenger


def rollback(db: Session, dataset_id: int) -> ModelVersion:
    """Restore the most recently superseded champion of a dataset in one step."""
    from app.db.models import Dataset  # local import keeps module imports light
    from app.services.registry import registered_model_name

    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise ModelNotFoundError(f"Dataset {dataset_id} not found.")
    current = get_current_champion(db, dataset_id)
    archived = db.scalars(
        select(ModelVersion)
        .where(
            ModelVersion.registered_name == registered_model_name(dataset.name),
            ModelVersion.tag == ModelTag.ARCHIVED.value,
            ModelVersion.archived_at.is_not(None),
        )
        .order_by(ModelVersion.archived_at.desc())
    ).all()
    previous = next(
        (m for m in archived if m.lineage_json.get("archived_reason") == ARCHIVE_SUPERSEDED),
        None,
    )
    if previous is None:
        raise RetrainError("No previous champion to roll back to.")

    now = datetime.now(UTC)
    current.tag = ModelTag.ARCHIVED.value
    current.archived_at = now
    current.lineage_json = {**current.lineage_json, "archived_reason": ARCHIVE_ROLLED_BACK}
    db.flush()
    previous.tag = ModelTag.CHAMPION.value
    previous.archived_at = None
    previous.promoted_at = now
    previous.lineage_json = {
        k: v for k, v in previous.lineage_json.items() if k != "archived_reason"
    }
    db.commit()

    configure_mlflow()
    set_registry_tag(current.registered_name, current.version, ModelTag.ARCHIVED.value)
    set_registry_tag(previous.registered_name, previous.version, ModelTag.CHAMPION.value)
    logger.info("Rolled back", extra={"restored_version_id": previous.id})
    return previous
