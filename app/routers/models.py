"""Model routes: detail with lineage and importance, and human-approved promotion."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.models import ModelVersion
from app.db.session import get_db
from app.schemas.api import FeatureImportance, LeaderboardRow, ModelDetail, PromoteRequest
from app.services.queries import feature_importance_for, version_row
from app.services.retrain import RetrainError, promote
from app.services.serving import ModelNotFoundError

router = APIRouter(prefix="/models", tags=["models"])


@router.get("/{version_id}", response_model=ModelDetail)
def model_detail(version_id: int, db: Session = Depends(get_db)) -> ModelDetail:
    """Model KPIs, hyper-parameters, lineage JSON and raw-feature importance."""
    mv = db.get(ModelVersion, version_id)
    if mv is None:
        raise HTTPException(status_code=404, detail=f"Model version {version_id} not found.")
    importance = [FeatureImportance(**row) for row in feature_importance_for(mv)]
    return ModelDetail(
        version=LeaderboardRow(**version_row(mv)),
        params=mv.params_json or {},
        lineage=mv.lineage_json or {},
        metrics=mv.metrics_json or {},
        latency_p95_ms=(mv.metrics_json or {}).get("latency_p95_ms"),
        feature_importance=importance,
    )


@router.post("/{version_id}/promote", response_model=LeaderboardRow)
def promote_model(
    version_id: int, body: PromoteRequest, db: Session = Depends(get_db)
) -> LeaderboardRow:
    """Promote a gate-passed challenger. Requires confirm=true (human in the loop)."""
    try:
        challenger = promote(db, version_id, confirm=body.confirm)
    except RetrainError as exc:
        message = str(exc)
        status = 400 if "confirm" in message else 409
        raise HTTPException(status_code=status, detail=message) from exc
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return LeaderboardRow(**version_row(challenger))
