"""Background job wrappers. Each opens its own DB session, so it can run in a thread."""

from __future__ import annotations

from typing import Any

from app.db.session import session_scope
from app.services.retrain import RetrainError, run_retrain
from app.services.training import TrainingError, TrainingOptions, run_training
from app.utils.logger import get_logger

logger = get_logger(__name__)


def run_training_job(dataset_id: int, options: dict[str, Any]) -> None:
    """Train a dataset in the background. Errors are logged; the experiment row shows status."""
    try:
        with session_scope() as db:
            run_training(db, dataset_id, TrainingOptions(**options))
    except TrainingError as exc:
        logger.error(
            "Background training failed", extra={"dataset_id": dataset_id, "reason": str(exc)}
        )
    except Exception:
        logger.exception("Unexpected training crash", extra={"dataset_id": dataset_id})


def run_retrain_job(champion_version_id: int, reason: str) -> None:
    """Retrain from a champion in the background. Never promotes; a human confirms."""
    try:
        with session_scope() as db:
            run_retrain(db, champion_version_id, reason)
    except RetrainError as exc:
        logger.error(
            "Background retrain failed", extra={"champion": champion_version_id, "reason": str(exc)}
        )
    except Exception:
        logger.exception("Unexpected retrain crash", extra={"champion": champion_version_id})
