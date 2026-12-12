"""Read-side queries for the API and dashboard. Everything returns plain dicts or models."""

from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.enums import ModelTag
from app.db.models import (
    Alert,
    Dataset,
    DriftReport,
    Experiment,
    ModelVersion,
    PredictionLog,
    RetrainJob,
)
from app.services.features import feature_importance_by_raw
from app.services.registry import registered_model_name
from app.services.serving import load_pipeline, schema_from_lineage


def versions_for_dataset(db: Session, dataset: Dataset) -> list[ModelVersion]:
    """All model versions registered under this dataset's name, oldest first."""
    return list(
        db.scalars(
            select(ModelVersion)
            .where(ModelVersion.registered_name == registered_model_name(dataset.name))
            .order_by(ModelVersion.created_at, ModelVersion.id)
        ).all()
    )


def champion_for(db: Session, dataset: Dataset) -> ModelVersion | None:
    """Current champion of a dataset, or None if not trained yet."""
    return db.scalar(
        select(ModelVersion)
        .where(
            ModelVersion.registered_name == registered_model_name(dataset.name),
            ModelVersion.tag == ModelTag.CHAMPION.value,
        )
        .limit(1)
    )


def version_row(mv: ModelVersion) -> dict[str, Any]:
    """Leaderboard row for one model version."""
    return {
        "version_id": mv.id,
        "experiment_id": mv.experiment_id,
        "algo": mv.algo,
        "tag": mv.tag,
        "metric_name": mv.metric_name,
        "cv_mean": mv.cv_mean,
        "cv_std": mv.cv_std,
        "test_score": mv.test_score,
        "latency_ms": mv.latency_ms,
        "size_kb": mv.size_kb,
        "train_time_sec": mv.train_time_sec,
        "created_at": mv.created_at,
        "promoted_at": mv.promoted_at,
        "mlflow_run_id": mv.mlflow_run_id,
    }


def feature_importance_for(mv: ModelVersion) -> list[dict[str, Any]]:
    """Raw-feature importance of a stored model, sorted high to low."""
    pipeline = load_pipeline(mv)
    importance = feature_importance_by_raw(pipeline, schema_from_lineage(mv))
    ranked = sorted(importance.items(), key=lambda item: item[1], reverse=True)
    return [{"feature": name, "importance": float(value)} for name, value in ranked]


def report_out(report: DriftReport) -> dict[str, Any]:
    """Drift report as a JSON-ready dict for the API and charts."""
    return {
        "id": report.id,
        "model_version_id": report.model_version,
        "created_at": report.created_at,
        "window_start": report.window_start,
        "window_end": report.window_end,
        "n_rows": report.n_rows,
        "n_labeled": report.n_labeled,
        "health_score": report.health_score,
        "status": report.status,
        "data_penalty": report.data_penalty,
        "pred_penalty": report.pred_penalty,
        "perf_penalty": report.perf_penalty,
        "pred_psi": report.pred_psi,
        "perf_metric": report.perf_metric,
        "perf_drop": report.perf_drop,
        "psi": report.psi_json,
        "ks": report.ks_json,
        "details": report.details_json or {},
    }


def reports_for_dataset(db: Session, dataset: Dataset, limit: int) -> list[DriftReport]:
    """Latest drift reports across all versions of a dataset, oldest first."""
    ids = [m.id for m in versions_for_dataset(db, dataset)]
    if not ids:
        return []
    rows = db.scalars(
        select(DriftReport)
        .where(DriftReport.model_version.in_(ids))
        .order_by(DriftReport.created_at.desc(), DriftReport.id.desc())
        .limit(limit)
    ).all()
    return list(reversed(rows))


def open_alerts_for_dataset(db: Session, dataset: Dataset, open_only: bool = True) -> list[Alert]:
    """Alerts of all versions of a dataset (newest first)."""
    ids = [m.id for m in versions_for_dataset(db, dataset)]
    if not ids:
        return []
    stmt = select(Alert).where(Alert.model_version.in_(ids)).order_by(Alert.created_at.desc())
    if open_only:
        stmt = stmt.where(Alert.resolved_at.is_(None))
    return list(db.scalars(stmt.limit(200)).all())


def retrain_jobs_for_dataset(db: Session, dataset: Dataset, limit: int = 50) -> list[RetrainJob]:
    """Retrain jobs whose champion or challenger belongs to this dataset."""
    ids = [m.id for m in versions_for_dataset(db, dataset)]
    if not ids:
        return []
    return list(
        db.scalars(
            select(RetrainJob)
            .where(RetrainJob.champion_version.in_(ids) | RetrainJob.challenger_version.in_(ids))
            .order_by(RetrainJob.created_at.desc(), RetrainJob.id.desc())
            .limit(limit)
        ).all()
    )


def experiments_for_dataset(db: Session, dataset_id: int, limit: int = 50) -> list[Experiment]:
    """Experiments of a dataset, newest first."""
    return list(
        db.scalars(
            select(Experiment)
            .where(Experiment.dataset_id == dataset_id)
            .order_by(Experiment.started_at.desc(), Experiment.id.desc())
            .limit(limit)
        ).all()
    )


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), 95))


def monitor_summary(db: Session, dataset: Dataset) -> dict[str, Any]:
    """Numbers for the top metric strip of the monitoring screens."""
    versions = versions_for_dataset(db, dataset)
    ids = [m.id for m in versions]
    champion = champion_for(db, dataset)
    latest = reports_for_dataset(db, dataset, limit=1)
    latest_report = latest[-1] if latest else None
    predictions_total = 0
    labeled_total = 0
    latency: list[float] = []
    if ids:
        predictions_total = int(
            db.scalar(
                select(func.count())
                .select_from(PredictionLog)
                .where(PredictionLog.model_version.in_(ids))
            )
            or 0
        )
        labeled_total = int(
            db.scalar(
                select(func.count())
                .select_from(PredictionLog)
                .where(
                    PredictionLog.model_version.in_(ids), PredictionLog.ground_truth.is_not(None)
                )
            )
            or 0
        )
    if champion is not None:
        latency = [
            float(v)
            for v in db.scalars(
                select(PredictionLog.latency_ms)
                .where(
                    PredictionLog.model_version == champion.id,
                    PredictionLog.latency_ms.is_not(None),
                )
                .order_by(PredictionLog.id.desc())
                .limit(500)
            ).all()
        ]
    max_psi = None
    if latest_report is not None:
        values = [v for v in latest_report.psi_json.values() if v is not None]
        max_psi = float(max(values)) if values else None
    return {
        "dataset_id": dataset.id,
        "datasets_total": int(db.scalar(select(func.count()).select_from(Dataset)) or 0),
        "experiments_total": int(
            db.scalar(
                select(func.count())
                .select_from(Experiment)
                .where(Experiment.dataset_id == dataset.id)
            )
            or 0
        ),
        "champion_version_id": champion.id if champion else None,
        "champion_algo": champion.algo if champion else None,
        "health_score": latest_report.health_score if latest_report else None,
        "status": latest_report.status if latest_report else None,
        "max_psi": max_psi,
        "latency_p95_ms": _p95(latency),
        "predictions_total": predictions_total,
        "labeled_total": labeled_total,
        "open_alerts": len(open_alerts_for_dataset(db, dataset, open_only=True)),
    }


def recent_predictions(db: Session, dataset: Dataset, limit: int) -> list[PredictionLog]:
    """Most recent logged predictions of any version of the dataset."""
    ids = [m.id for m in versions_for_dataset(db, dataset)]
    if not ids:
        return []
    return list(
        db.scalars(
            select(PredictionLog)
            .where(PredictionLog.model_version.in_(ids))
            .order_by(PredictionLog.created_at.desc(), PredictionLog.id.desc())
            .limit(limit)
        ).all()
    )


def _severity_for_report(status: str) -> str:
    return {"critical": "critical", "warning": "warning"}.get(status, "success")


def events_for_dataset(db: Session, dataset: Dataset, limit: int = 30) -> list[dict[str, Any]]:
    """Merged activity feed: alerts, drift checks, retrain jobs and training runs."""
    events: list[dict[str, Any]] = []
    for alert in open_alerts_for_dataset(db, dataset, open_only=False)[:limit]:
        events.append(
            {
                "kind": "alert",
                "at": alert.created_at,
                "title": alert.title,
                "severity": alert.severity,
                "detail": {"resolved": alert.resolved_at is not None, "alert_id": alert.id},
            }
        )
    for report in reports_for_dataset(db, dataset, limit=limit):
        events.append(
            {
                "kind": "drift",
                "at": report.created_at,
                "title": f"Drift check: health {report.health_score:.1f} ({report.status})",
                "severity": _severity_for_report(report.status),
                "detail": {"report_id": report.id, "rows": report.n_rows},
            }
        )
    for job in retrain_jobs_for_dataset(db, dataset, limit=limit):
        events.append(
            {
                "kind": "retrain",
                "at": job.created_at,
                "title": f"Retrain {job.status}" + (f" · {job.decision}" if job.decision else ""),
                "severity": "warning"
                if job.decision == "pending_confirmation"
                else ("critical" if job.status == "failed" else "success"),
                "detail": {"job_id": job.id, "error": job.error_message},
            }
        )
    for exp in experiments_for_dataset(db, dataset.id, limit=limit):
        events.append(
            {
                "kind": "training",
                "at": exp.started_at,
                "title": f"Training run {exp.status}",
                "severity": "critical" if exp.status == "failed" else "success",
                "detail": {"experiment_id": exp.id},
            }
        )
    events.sort(key=lambda e: e["at"], reverse=True)
    return events[:limit]
