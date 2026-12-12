"""Monitoring routes: run a drift check, summary strip, report trend and activity feed."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.models import Dataset
from app.db.session import get_db
from app.schemas.api import DriftReportOut, EventOut, MonitorSummary
from app.services.drift import DriftError, run_drift_check
from app.services.queries import (
    events_for_dataset,
    monitor_summary,
    report_out,
    reports_for_dataset,
)

router = APIRouter(prefix="/monitor", tags=["monitor"])


def _dataset_or_404(db: Session, dataset_id: int) -> Dataset:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return dataset


@router.post("/{dataset_id}/check", response_model=DriftReportOut)
def run_check(
    dataset_id: int,
    window: int | None = Query(default=None, ge=30, le=5000),
    db: Session = Depends(get_db),
) -> DriftReportOut:
    """Run a drift check on the champion now and store the report."""
    dataset = _dataset_or_404(db, dataset_id)
    from app.services.queries import champion_for

    champion = champion_for(db, dataset)
    if champion is None:
        raise HTTPException(status_code=404, detail="No champion yet. Train this dataset first.")
    try:
        report = run_drift_check(db, champion.id, window_size=window)
    except DriftError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return DriftReportOut(**report_out(report))


@router.get("/{dataset_id}/summary", response_model=MonitorSummary)
def summary(dataset_id: int, db: Session = Depends(get_db)) -> MonitorSummary:
    """Metric strip: champion, health, max PSI, p95 latency, counts and open alerts."""
    return MonitorSummary(**monitor_summary(db, _dataset_or_404(db, dataset_id)))


@router.get("/{dataset_id}/reports", response_model=list[DriftReportOut])
def reports(
    dataset_id: int, limit: int = Query(default=100, ge=1, le=500), db: Session = Depends(get_db)
) -> list[DriftReportOut]:
    """Drift reports over time, oldest first (for the health trend)."""
    dataset = _dataset_or_404(db, dataset_id)
    return [DriftReportOut(**report_out(r)) for r in reports_for_dataset(db, dataset, limit)]


@router.get("/{dataset_id}/events", response_model=list[EventOut])
def events(
    dataset_id: int, limit: int = Query(default=30, ge=1, le=200), db: Session = Depends(get_db)
) -> list[EventOut]:
    """Live activity rail: alerts, drift checks, retrains and training runs."""
    return [EventOut(**e) for e in events_for_dataset(db, _dataset_or_404(db, dataset_id), limit)]
