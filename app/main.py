"""FastAPI application entry point.

Run from the project root:
    uvicorn app.main:app --reload --port 8000
Interactive docs: http://127.0.0.1:8000/docs

Security: when RECALIBRA_API_KEY is set, every router requires the X-API-Key header.
/healthz is always open for cloud health checks.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError

from app import __version__
from app.config import get_settings
from app.db.session import dispose_engine
from app.routers.alerts import router as alerts_router
from app.routers.datasets import router as datasets_router
from app.routers.experiments import router as experiments_router
from app.routers.explain import router as explain_router
from app.routers.models import router as models_router
from app.routers.monitor import router as monitor_router
from app.routers.predict import router as predict_router
from app.routers.simulator import router as simulator_router
from app.routers.system import router as system_router
from app.security import require_api_key
from app.services.ingestion import IngestionError
from app.services.scheduler import start_scheduler, stop_scheduler
from app.services.serving import ModelArtifactError
from app.utils.logger import configure_logging

PROTECTED_ROUTERS = (
    datasets_router,
    experiments_router,
    models_router,
    monitor_router,
    alerts_router,
    explain_router,
    simulator_router,
    predict_router,
    system_router,
)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Start the background scheduler (not in tests) and close DB connections on shutdown."""
    settings = get_settings()
    if settings.app_env != "testing":
        start_scheduler()
    yield
    stop_scheduler()
    dispose_engine()


def create_app() -> FastAPI:
    """Build the FastAPI app with routers, API-key protection, logging and CORS."""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Recalibra: self-healing ML Ops API (serving, drift, retrain, explain).",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key"],
    )
    for router in PROTECTED_ROUTERS:
        app.include_router(router, dependencies=[Depends(require_api_key)])

    @app.exception_handler(OperationalError)
    async def database_unavailable(_: Request, exc: OperationalError) -> JSONResponse:
        """Database down or unreachable: answer 503 so load balancers retry, not 500."""
        return JSONResponse(
            status_code=503,
            content={"detail": "Database unavailable. Try again shortly."},
        )

    @app.exception_handler(IngestionError)
    async def dataset_problem(_: Request, exc: IngestionError) -> JSONResponse:
        """Stored data is missing or unreadable: a client-visible 422, never a bare 500."""
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(ModelArtifactError)
    async def model_unavailable(_: Request, exc: ModelArtifactError) -> JSONResponse:
        """Model file missing from the MLflow store: 503 so clients know to retry or retrain."""
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/healthz", tags=["system"])
    def healthz() -> dict[str, str]:
        """Liveness probe. Always open, never touches the database."""
        return {"status": "ok"}

    return app


app = create_app()
