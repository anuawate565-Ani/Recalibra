"""Unit tests for the APScheduler job set (no database, no running scheduler)."""

from __future__ import annotations

from pathlib import Path

import pytest
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from app.config import PROJECT_ROOT, load_app_config
from app.services import scheduler as scheduler_module


@pytest.fixture()
def cfg_without_env(monkeypatch):
    cfg = load_app_config(PROJECT_ROOT / "configs" / "config.yaml")
    monkeypatch.setattr(scheduler_module, "get_app_config", lambda: cfg)
    return cfg


def test_build_scheduler_registers_both_jobs(cfg_without_env) -> None:
    sched = scheduler_module.build_scheduler()
    jobs = {job.id: job for job in sched.get_jobs()}
    assert set(jobs) == {scheduler_module.DRIFT_JOB_ID, scheduler_module.RETRAIN_JOB_ID}
    assert isinstance(jobs[scheduler_module.DRIFT_JOB_ID].trigger, IntervalTrigger)
    assert isinstance(jobs[scheduler_module.RETRAIN_JOB_ID].trigger, CronTrigger)
    assert jobs[scheduler_module.DRIFT_JOB_ID].trigger.interval.total_seconds() == 10 * 60


def test_scheduler_status_is_empty_when_not_running() -> None:
    scheduler_module.stop_scheduler()
    assert scheduler_module.scheduler_status() == {"running": False, "jobs": []}


def test_config_file_is_a_valid_yaml_for_the_scheduler() -> None:
    cfg = load_app_config(Path(PROJECT_ROOT / "configs" / "config.yaml"))
    assert cfg.scheduler.retrain_check_cron.count(" ") == 4
