"""HTTP routes for prediction, batch prediction and feedback."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.predict import FeedbackRequest, PredictRequest, PredictResponse
from app.services.features import FeatureFrameError
from app.services.serving import (
    ModelNotFoundError,
    ServingError,
    attach_feedback,
    get_current_champion,
    load_context,
    predict_one,
    score_records,
)

router = APIRouter(tags=["predict"])


class BatchPredictRequest(BaseModel):
    """Score several records with the champion of one dataset."""

    dataset_id: int = Field(gt=0)
    records: list[dict[str, Any]] = Field(min_length=1, max_length=1000)


class BatchPredictOut(BaseModel):
    """Batch results in input order."""

    dataset_id: int
    model_version_id: int
    items: list[PredictResponse]


@router.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, db: Session = Depends(get_db)) -> PredictResponse:
    """Score one record with the dataset's champion model and log the prediction."""
    try:
        output = predict_one(db, body.dataset_id, body.features)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ServingError, FeatureFrameError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictResponse(
        request_id=output.request_id,
        dataset_id=body.dataset_id,
        model_version_id=output.model_version_id,
        algo=output.algo,
        prediction=output.prediction,
        probability=output.probability,
        latency_ms=round(output.latency_ms, 4),
        warnings=list(output.warnings),
    )


@router.post("/predict/batch", response_model=BatchPredictOut)
def predict_batch(body: BatchPredictRequest, db: Session = Depends(get_db)) -> BatchPredictOut:
    """Score many records in one database transaction."""
    try:
        champion = get_current_champion(db, body.dataset_id)
        ctx = load_context(db, champion.id)
        outputs = score_records(db, ctx, body.records)
        db.commit()
    except ModelNotFoundError as exc:
        db.rollback()
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ServingError, FeatureFrameError) as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    items = [
        PredictResponse(
            request_id=o.request_id,
            dataset_id=body.dataset_id,
            model_version_id=o.model_version_id,
            algo=o.algo,
            prediction=o.prediction,
            probability=o.probability,
            latency_ms=round(o.latency_ms, 4),
            warnings=list(o.warnings),
        )
        for o in outputs
    ]
    return BatchPredictOut(dataset_id=body.dataset_id, model_version_id=champion.id, items=items)


@router.post("/feedback")
def feedback(body: FeedbackRequest, db: Session = Depends(get_db)) -> dict[str, str]:
    """Attach the actual outcome to a past prediction."""
    try:
        attach_feedback(db, body.request_id, body.ground_truth)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ServingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "stored", "request_id": body.request_id}
