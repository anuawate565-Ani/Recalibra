"""Dataset routes: upload, list, detail, preview, baseline and rollback."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.enums import TaskType
from app.db.models import Dataset
from app.db.session import get_db
from app.schemas.api import DatasetOut, DatasetPreview, RollbackOut
from app.services.baseline import BaselineError, create_dataset_baseline
from app.services.ingestion import IngestionError, ingest_dataset, load_dataset_frame
from app.services.retrain import RetrainError, rollback
from app.services.serving import ModelNotFoundError
from app.services.simulator import frame_to_records

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _dataset_out(dataset: Dataset) -> DatasetOut:
    return DatasetOut(
        id=dataset.id,
        name=dataset.name,
        rows=dataset.rows,
        cols=dataset.cols,
        task_type=dataset.task_type,
        target=dataset.target,
        sha256=dataset.sha256,
        created_at=dataset.created_at,
        profile=dataset.profile_json or {},
    )


def _get_or_404(db: Session, dataset_id: int) -> Dataset:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return dataset


@router.get("", response_model=list[DatasetOut])
def list_datasets(db: Session = Depends(get_db)) -> list[DatasetOut]:
    """All datasets, newest first."""
    rows = db.scalars(select(Dataset).order_by(Dataset.id.desc())).all()
    return [_dataset_out(row) for row in rows]


@router.post("", response_model=DatasetOut, status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    name: str = Form(...),
    target: str = Form(...),
    task_type: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> DatasetOut:
    """Upload a CSV or XLSX, validate it, store parquet and build the baseline."""
    content = await file.read()
    try:
        task = TaskType(task_type) if task_type else None
        dataset, _ = ingest_dataset(
            db,
            name=name,
            filename=file.filename or "upload.csv",
            content=content,
            target=target.strip(),
            task_type=task,
        )
        create_dataset_baseline(db, dataset.id)
        db.commit()
    except (IngestionError, BaselineError, ValueError) as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _dataset_out(dataset)


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: int, db: Session = Depends(get_db)) -> DatasetOut:
    """One dataset with its profile (columns, warnings, target summary)."""
    return _dataset_out(_get_or_404(db, dataset_id))


@router.get("/{dataset_id}/preview", response_model=DatasetPreview)
def preview_dataset(
    dataset_id: int, rows: int = 50, db: Session = Depends(get_db)
) -> DatasetPreview:
    """First rows of the normalized dataset for the data preview table."""
    dataset = _get_or_404(db, dataset_id)
    frame = load_dataset_frame(dataset)
    rows = max(1, min(rows, 500))
    return DatasetPreview(columns=list(frame.columns), rows=frame_to_records(frame, rows))


@router.post("/{dataset_id}/baseline")
def rebuild_baseline(dataset_id: int, db: Session = Depends(get_db)) -> dict[str, int]:
    """Recreate the drift baseline (for example after changing the config)."""
    _get_or_404(db, dataset_id)
    try:
        baseline = create_dataset_baseline(db, dataset_id)
        db.commit()
    except BaselineError as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"baseline_id": baseline.id}


@router.post("/{dataset_id}/rollback", response_model=RollbackOut)
def rollback_dataset(dataset_id: int, db: Session = Depends(get_db)) -> RollbackOut:
    """Restore the previously superseded champion."""
    _get_or_404(db, dataset_id)
    try:
        restored = rollback(db, dataset_id)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RetrainError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return RollbackOut(dataset_id=dataset_id, restored_version_id=restored.id)
