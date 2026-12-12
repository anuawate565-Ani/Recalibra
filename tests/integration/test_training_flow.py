"""End-to-end: upload -> baseline -> train on the real PostgreSQL database.

Skipped automatically when DATABASE_URL is missing or the database is unreachable.
The test dataset is deleted at the end, so nothing is left in the database.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from sklearn.datasets import load_breast_cancer
from sqlalchemy import select

from app.config import ConfigurationError, get_settings
from app.db.enums import ExperimentStatus, ModelTag
from app.db.models import Baseline, Dataset, ModelVersion
from app.db.session import DatabaseConnectionError, check_connection, init_db, session_scope
from app.services.baseline import create_dataset_baseline
from app.services.ingestion import ingest_dataset
from app.services.training import TrainingOptions, run_training

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def database_ready() -> None:
    try:
        get_settings()
        check_connection()
    except (ConfigurationError, DatabaseConnectionError) as exc:
        pytest.skip(f"PostgreSQL not available: {exc}")
    init_db()


@pytest.fixture()
def mlflow_tmp(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    get_settings.cache_clear()


def test_upload_baseline_train_flow(database_ready, mlflow_tmp) -> None:
    frame = load_breast_cancer(as_frame=True).frame
    content = frame.to_csv(index=False).encode("utf-8")
    name = f"it_bc_{uuid.uuid4().hex[:8]}"

    with session_scope() as db:
        dataset, profile = ingest_dataset(
            db, name=name, filename="breast_cancer.csv", content=content, target="target"
        )
        dataset_id = dataset.id
        file_path = Path(dataset.file_path)
        create_dataset_baseline(db, dataset_id)
    try:
        assert profile.task_type == "classification"
        with session_scope() as db:
            experiment = run_training(
                db,
                dataset_id,
                TrainingOptions(
                    models=("logistic", "random_forest"), cv_folds=3, tuning_enabled=False
                ),
            )
            assert experiment.status == ExperimentStatus.DONE.value
            versions = db.scalars(
                select(ModelVersion).where(ModelVersion.experiment_id == experiment.id)
            ).all()
            assert len(versions) == 2
            assert sum(v.tag == ModelTag.CHAMPION.value for v in versions) == 1
            assert all(v.test_score > 0.8 for v in versions)
            assert (
                db.scalar(select(Baseline.id).where(Baseline.dataset_id == dataset_id)) is not None
            )
    finally:
        with session_scope() as db:
            dataset = db.get(Dataset, dataset_id)
            if dataset is not None:
                db.delete(dataset)
        file_path.unlink(missing_ok=True)
        (get_settings().baselines_dir / f"{dataset_id}.json").unlink(missing_ok=True)
