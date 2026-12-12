"""Needs a reachable PostgreSQL (DATABASE_URL in .env). Skipped automatically otherwise.

Everything runs inside a transaction that is rolled back, so no test data is left behind.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import ConfigurationError, get_settings
from app.db.models import Dataset, Experiment, ModelVersion, PredictionLog
from app.db.session import DatabaseConnectionError, check_connection, get_engine, init_db

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def ready_engine():
    try:
        get_settings()
        check_connection()
    except (ConfigurationError, DatabaseConnectionError) as exc:
        pytest.skip(f"PostgreSQL not available: {exc}")
    init_db()
    return get_engine()


@pytest.fixture()
def db(ready_engine):
    """Session bound to a connection whose outer transaction is always rolled back."""
    connection = ready_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, autoflush=False, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


def _dataset() -> Dataset:
    return Dataset(
        name="demo",
        file_path="artifacts/datasets/1.parquet",
        sha256="a" * 64,
        rows=1000,
        cols=10,
        task_type="classification",
        target="label",
    )


def _model(experiment_id: int, version: int, tag: str | None) -> ModelVersion:
    return ModelVersion(
        experiment_id=experiment_id,
        registered_name="recalibra_demo",
        algo="xgboost",
        version=version,
        mlflow_run_id=f"run{version}",
        metric_name="roc_auc",
        tag=tag,
    )


def test_insert_and_read_back_full_chain(db: Session) -> None:
    dataset = _dataset()
    db.add(dataset)
    db.flush()
    experiment = Experiment(dataset_id=dataset.id, config_json={"cv_folds": 5})
    db.add(experiment)
    db.flush()
    model = _model(experiment.id, 1, "champion")
    db.add(model)
    db.flush()
    log = PredictionLog(
        request_id="req-1",
        model_version=model.id,
        input_json={"age": 31},
        prediction=1.0,
        probability=0.83,
    )
    db.add(log)
    db.flush()

    fetched = db.scalars(select(PredictionLog).where(PredictionLog.request_id == "req-1")).one()
    assert fetched.input_json == {"age": 31}
    assert fetched.created_at.tzinfo is not None
    assert experiment.status == "queued"


def test_only_one_champion_per_registered_name(db: Session) -> None:
    dataset = _dataset()
    db.add(dataset)
    db.flush()
    experiment = Experiment(dataset_id=dataset.id)
    db.add(experiment)
    db.flush()
    db.add(_model(experiment.id, 1, "champion"))
    db.add(_model(experiment.id, 2, "challenger"))
    db.flush()
    db.add(_model(experiment.id, 3, "champion"))
    with pytest.raises(IntegrityError):
        db.flush()


def test_invalid_enum_value_is_rejected(db: Session) -> None:
    bad = _dataset()
    bad.task_type = "clustering"
    db.add(bad)
    with pytest.raises(IntegrityError):
        db.flush()
