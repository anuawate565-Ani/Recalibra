"""APScheduler background jobs: periodic drift checks and a retrain sweep.

Safety rules:
* Scheduled jobs NEVER promote a challenger. They only create challengers that wait for
  a human to confirm (blueprint: human-in-the-loop promotion).
* One failing dataset never stops the sweep for the others.
"""

from __future__ import annotations

from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from mlflow.exceptions import MlflowException
from sqlalchemy import select

from app.config import get_app_config
from app.db.enums import RetrainDecision, RetrainStatus
from app.db.models import Dataset, RetrainJob
from app.db.session import session_scope
from app.services.drift import DriftError, run_drift_check
from app.services.queries import champion_for, reports_for_dataset
from app.services.retrain import run_retrain
from app.services.serving import ModelArtifactError, ModelNotFoundError, is_missing_model_error
from app.utils.logger import get_logger

logger = get_logger(__name__)

DRIFT_JOB_ID = "drift-check"
RETRAIN_JOB_ID = "retrain-sweep"
_scheduler: BackgroundScheduler | None = None


def _dataset_ids() -> list[int]:
    with session_scope() as db:
        return list(db.scalars(select(Dataset.id).order_by(Dataset.id)).all())


def drift_check_all() -> dict[str, int]:
    """Run a drift check for the champion of every dataset that has one."""
    counts = {"checked": 0, "skipped": 0, "failed": 0}
    for dataset_id in _dataset_ids():
        champion_id: int | None = None
        try:
            with session_scope() as db:
                dataset = db.get(Dataset, dataset_id)
                champion = champion_for(db, dataset) if dataset else None
                if champion is None:
                    counts["skipped"] += 1
                    continue
                champion_id = champion.id
                run_drift_check(db, champion_id)
                counts["checked"] += 1
        except DriftError as exc:
            counts["skipped"] += 1
            logger.info("Drift check skipped", extra={"dataset_id": dataset_id, "reason": str(exc)})
        except (ModelArtifactError, ModelNotFoundError, MlflowException) as exc:
            if is_missing_model_error(exc):
                counts["skipped"] += 1
                logger.warning(
                    "Drift check skipped for stale model missing from MLflow store",
                    extra={
                        "dataset_id": dataset_id,
                        "model_version_id": champion_id,
                        "reason": str(exc),
                    },
                )
            else:
                counts["failed"] += 1
                logger.exception("Drift check failed", extra={"dataset_id": dataset_id})
        except Exception:
            counts["failed"] += 1
            logger.exception("Drift check failed", extra={"dataset_id": dataset_id})
    logger.info("Scheduled drift check finished", extra=counts)
    return counts


def retrain_sweep() -> dict[str, int]:
    """Start a retrain for champions whose latest drift status is critical.

    Skipped when a retrain is already running or waiting for confirmation.
    """
    counts = {"started": 0, "skipped": 0, "failed": 0}
    for dataset_id in _dataset_ids():
        try:
            with session_scope() as db:
                dataset = db.get(Dataset, dataset_id)
                champion = champion_for(db, dataset) if dataset else None
                if champion is None:
                    counts["skipped"] += 1
                    continue
                latest = reports_for_dataset(db, dataset, limit=1)
                if not latest or latest[-1].status != "critical":
                    counts["skipped"] += 1
                    continue
                busy = db.scalar(
                    select(RetrainJob.id)
                    .where(
                        RetrainJob.champion_version == champion.id,
                        (RetrainJob.status == RetrainStatus.RUNNING.value)
                        | (RetrainJob.decision == RetrainDecision.PENDING_CONFIRMATION.value),
                    )
                    .limit(1)
                )
                if busy is not None:
                    counts["skipped"] += 1
                    continue
                run_retrain(db, champion.id, reason="scheduled sweep: critical drift")
                counts["started"] += 1
        except Exception:
            counts["failed"] += 1
            logger.exception("Retrain sweep failed", extra={"dataset_id": dataset_id})
    logger.info("Scheduled retrain sweep finished", extra=counts)
    return counts


def build_scheduler() -> BackgroundScheduler:
    """Create the scheduler with its jobs, without starting it (easy to test)."""
    cfg = get_app_config()
    scheduler = BackgroundScheduler(timezone="UTC", daemon=True)
    scheduler.add_job(
        drift_check_all,
        IntervalTrigger(minutes=cfg.scheduler.drift_check_minutes),
        id=DRIFT_JOB_ID,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    scheduler.add_job(
        retrain_sweep,
        CronTrigger.from_crontab(cfg.scheduler.retrain_check_cron, timezone="UTC"),
        id=RETRAIN_JOB_ID,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    return scheduler


def start_scheduler() -> BackgroundScheduler:
    """Start the process-wide scheduler (idempotent)."""
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        return _scheduler
    _scheduler = build_scheduler()
    _scheduler.start()
    logger.info("Scheduler started", extra={"jobs": [j.id for j in _scheduler.get_jobs()]})
    return _scheduler


def stop_scheduler() -> None:
    """Stop the scheduler if it is running."""
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        _scheduler.shutdown(wait=False)
    _scheduler = None


def scheduler_status() -> dict[str, Any]:
    """Running flag and next run time of every job (for the status endpoint)."""
    if _scheduler is None or not _scheduler.running:
        return {"running": False, "jobs": []}
    jobs = [
        {
            "id": job.id,
            "next_run_time": job.next_run_time.isoformat() if job.next_run_time else None,
        }
        for job in _scheduler.get_jobs()
    ]
    return {"running": True, "jobs": jobs}
