"""Explanation routes: recent predictions to pick from, and SHAP explanations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.models import Dataset
from app.db.session import get_db
from app.schemas.api import ExplainResponse, RecentPrediction
from app.services.explain import ExplainError, explain_request
from app.services.queries import recent_predictions
from app.services.serving import ModelNotFoundError

router = APIRouter(tags=["explain"])


@router.get("/predictions/recent", response_model=list[RecentPrediction])
def recent(
    dataset_id: int = Query(..., gt=0),
    limit: int = Query(default=20, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[RecentPrediction]:
    """Recent predictions of a dataset, to pick one for explanation."""
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return [
        RecentPrediction(
            request_id=p.request_id,
            created_at=p.created_at,
            model_version_id=p.model_version,
            prediction=p.prediction,
            probability=p.probability,
            ground_truth=p.ground_truth,
        )
        for p in recent_predictions(db, dataset, limit)
    ]


@router.get("/explain/{request_id}", response_model=ExplainResponse)
def explain(
    request_id: str, top_k: int = Query(default=8, ge=1, le=30), db: Session = Depends(get_db)
) -> ExplainResponse:
    """SHAP contributions for one logged prediction, in plain English."""
    try:
        result = explain_request(db, request_id, top_k=top_k)
    except ExplainError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ExplainResponse(**{k: result[k] for k in ExplainResponse.model_fields})
