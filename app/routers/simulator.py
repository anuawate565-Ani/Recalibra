"""Traffic simulator route used by the dashboard and scripts/simulate_traffic.py."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.api import TrafficOut, TrafficRequest
from app.services.serving import ModelNotFoundError
from app.services.simulator import simulate_traffic

router = APIRouter(prefix="/simulator", tags=["simulator"])


@router.post("/traffic", response_model=TrafficOut)
def send_traffic(body: TrafficRequest, db: Session = Depends(get_db)) -> TrafficOut:
    """Send normal or drifted traffic through the champion and store some feedback."""
    try:
        result = simulate_traffic(
            db,
            body.dataset_id,
            n=body.n,
            drifted=body.drifted,
            drift_factor=body.drift_factor,
            feedback_rate=body.feedback_rate,
            concept_shift=body.concept_shift,
            seed=body.seed,
        )
    except ModelNotFoundError as exc:
        db.rollback()
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return TrafficOut(**result)
