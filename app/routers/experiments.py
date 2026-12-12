"""Training routes: start a background run, list runs and the leaderboard."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.models import Dataset, ModelVersion
from app.db.session import get_db
from app.schemas.api import ExperimentCreate, ExperimentOut, LeaderboardRow, QueuedOut
from app.services.jobs import run_training_job
from app.services.queries import experiments_for_dataset, version_row, versions_for_dataset

router = APIRouter(tags=["experiments"])


@router.post("/experiments", response_model=QueuedOut, status_code=202)
def start_experiment(
    body: ExperimentCreate, background: BackgroundTasks, db: Session = Depends(get_db)
) -> QueuedOut:
    """Queue a training run. Poll GET /experiments?dataset_id=... for progress."""
    if db.get(Dataset, body.dataset_id) is None:
        raise HTTPException(status_code=404, detail=f"Dataset {body.dataset_id} not found.")
    options = body.model_dump(exclude={"dataset_id"}, exclude_none=True)
    if "models" in options:
        options["models"] = tuple(options["models"])
    background.add_task(run_training_job, body.dataset_id, options)
    return QueuedOut(
        status="queued", dataset_id=body.dataset_id, message="Training started in the background."
    )


@router.get("/experiments", response_model=list[ExperimentOut])
def list_experiments(
    dataset_id: int = Query(..., gt=0), db: Session = Depends(get_db)
) -> list[ExperimentOut]:
    """Training runs of one dataset, newest first."""
    return [
        ExperimentOut(
            id=e.id,
            dataset_id=e.dataset_id,
            status=e.status,
            progress=e.progress,
            error_message=e.error_message,
            config_json=e.config_json or {},
            started_at=e.started_at,
            finished_at=e.finished_at,
        )
        for e in experiments_for_dataset(db, dataset_id)
    ]


@router.get("/leaderboard", response_model=list[LeaderboardRow])
def leaderboard(
    dataset_id: int = Query(..., gt=0), db: Session = Depends(get_db)
) -> list[LeaderboardRow]:
    """Champion vs challenger leaderboard for one dataset (all registered versions)."""
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    versions: list[ModelVersion] = versions_for_dataset(db, dataset)
    rows = [LeaderboardRow(**version_row(v)) for v in versions]
    rows.sort(
        key=lambda r: (
            r.tag != "champion",
            -(r.cv_mean or 0.0) if r.metric_name != "rmse" else (r.cv_mean or 0.0),
        )
    )
    return rows
