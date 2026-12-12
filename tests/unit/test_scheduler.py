"""Unit tests for the APScheduler job set (no database, no running scheduler)."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from mlflow.exceptions import MlflowException

from app.config import PROJECT_ROOT, load_app_config
from app.services import scheduler as scheduler_module
from app.services.serving import ModelArtifactError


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


class _FakeSession:
    def __init__(self, datasets: dict[int, object]) -> None:
        self._datasets = datasets

    def get(self, _model: object, key: int) -> object | None:
        return self._datasets.get(key)


@pytest.mark.parametrize(
    "missing_exc",
    [
        ModelArtifactError("Model recalibra_old v1 could not be loaded from the MLflow store."),
        MlflowException(
            "Registered Model with name=recalibra_old not found",
            error_code="RESOURCE_DOES_NOT_EXIST",
        ),
        MlflowException("Model Version (name=recalibra_old, version=1) not found"),
    ],
)
def test_drift_check_all_skips_stale_missing_models_and_continues(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    missing_exc: Exception,
) -> None:
    datasets = {1: SimpleNamespace(id=1), 2: SimpleNamespace(id=2)}
    champions = {1: SimpleNamespace(id=101), 2: SimpleNamespace(id=202)}
    checked_champions: list[int] = []

    @contextmanager
    def _fake_scope():
        yield _FakeSession(datasets)

    def _fake_champion(_db: object, dataset: object) -> object | None:
        return champions.get(dataset.id)  # type: ignore[attr-defined]

    def _fake_drift_check(_db: object, champion_id: int) -> None:
        if champion_id == 101:
            raise missing_exc
        checked_champions.append(champion_id)

    monkeypatch.setattr(scheduler_module, "_dataset_ids", lambda: [1, 2])
    monkeypatch.setattr(scheduler_module, "session_scope", _fake_scope)
    monkeypatch.setattr(scheduler_module, "champion_for", _fake_champion)
    monkeypatch.setattr(scheduler_module, "run_drift_check", _fake_drift_check)

    with caplog.at_level(logging.WARNING):
        counts = scheduler_module.drift_check_all()

    assert counts == {"checked": 1, "skipped": 1, "failed": 0}
    assert checked_champions == [202]
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_drift_check_all_counts_unexpected_errors_as_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    datasets = {1: SimpleNamespace(id=1)}
    champions = {1: SimpleNamespace(id=101)}

    @contextmanager
    def _fake_scope():
        yield _FakeSession(datasets)

    monkeypatch.setattr(scheduler_module, "_dataset_ids", lambda: [1])
    monkeypatch.setattr(scheduler_module, "session_scope", _fake_scope)
    monkeypatch.setattr(
        scheduler_module, "champion_for", lambda _db, ds: champions.get(ds.id)  # type: ignore[attr-defined]
    )

    def _fail(_db: object, _champion_id: int) -> None:
        raise MlflowException("unexpected tracking failure")

    monkeypatch.setattr(scheduler_module, "run_drift_check", _fail)

    counts = scheduler_module.drift_check_all()
    assert counts == {"checked": 0, "skipped": 0, "failed": 1}
