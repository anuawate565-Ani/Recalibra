"""Alert and retrain routes."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.models import Alert, Dataset, RetrainJob
from app.db.session import get_db
from app.schemas.api import AlertOut, QueuedOut, RetrainJobOut, RetrainRequest
from app.services.jobs import run_retrain_job
from app.services.queries import champion_for, open_alerts_for_dataset, retrain_jobs_for_dataset

router = APIRouter(tags=["alerts"])


def _alert_out(alert: Alert) -> AlertOut:
    return AlertOut(
        id=alert.id,
        model_version_id=alert.model_version,
        severity=alert.severity,
        title=alert.title,
        detail=alert.detail_json or {},
        created_at=alert.created_at,
        resolved_at=alert.resolved_at,
    )


def _job_out(job: RetrainJob) -> RetrainJobOut:
    return RetrainJobOut(
        id=job.id,
        status=job.status,
        decision=job.decision,
        reason=job.reason,
        champion_version=job.champion_version,
        challenger_version=job.challenger_version,
        error_message=job.error_message,
        report=job.report_json,
        created_at=job.created_at,
        finished_at=job.finished_at,
    )


@router.get("/alerts", response_model=list[AlertOut])
def list_alerts(
    dataset_id: int = Query(..., gt=0),
    open_only: bool = True,
    db: Session = Depends(get_db),
) -> list[AlertOut]:
    """Alerts of a dataset (open only by default)."""
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return [_alert_out(a) for a in open_alerts_for_dataset(db, dataset, open_only=open_only)]


@router.post("/alerts/{alert_id}/resolve", response_model=AlertOut)
def resolve_alert(alert_id: int, db: Session = Depends(get_db)) -> AlertOut:
    """Mark an alert as resolved."""
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
    if alert.resolved_at is None:
        alert.resolved_at = datetime.now(UTC)
        db.commit()
    return _alert_out(alert)


@router.post("/retrain", response_model=QueuedOut, status_code=202)
def trigger_retrain(
    body: RetrainRequest, background: BackgroundTasks, db: Session = Depends(get_db)
) -> QueuedOut:
    """Queue a challenger retrain from the current champion. Never promotes automatically."""
    dataset = db.get(Dataset, body.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset {body.dataset_id} not found.")
    champion = champion_for(db, dataset)
    if champion is None:
        raise HTTPException(status_code=404, detail="No champion yet. Train this dataset first.")
    background.add_task(run_retrain_job, champion.id, body.reason)
    return QueuedOut(
        status="queued", dataset_id=body.dataset_id, message="Retrain started in the background."
    )


@router.get("/retrain/jobs", response_model=list[RetrainJobOut])
def list_retrain_jobs(
    dataset_id: int = Query(..., gt=0), db: Session = Depends(get_db)
) -> list[RetrainJobOut]:
    """Retrain history with the champion vs challenger report."""
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return [_job_out(j) for j in retrain_jobs_for_dataset(db, dataset)]
