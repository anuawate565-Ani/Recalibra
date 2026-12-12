"""System status for the dashboard header indicator."""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import text

from app.config import get_settings
from app.db.session import get_engine
from app.schemas.api import SystemStatus
from app.services.scheduler import scheduler_status

router = APIRouter(prefix="/system", tags=["system"])


@router.get("/status", response_model=SystemStatus)
def status() -> SystemStatus:
    """API, database, MLflow and scheduler status in one call."""
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
        database = "ok"
    except Exception as exc:  # report, never crash the dashboard
        database = f"error: {exc.__class__.__name__}"
    return SystemStatus(
        api="ok",
        database=database,
        mlflow_tracking_uri=get_settings().mlflow_tracking_uri,
        scheduler=scheduler_status(),
    )
