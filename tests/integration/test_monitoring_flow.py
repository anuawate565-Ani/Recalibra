"""End-to-end Phase 3: API serving -> feedback -> drift -> alerts -> retrain -> promote -> rollback.

Runs against the real PostgreSQL database (skipped if unreachable). The dataset and all
of its models, logs and jobs are deleted at the end.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer
from sqlalchemy import delete, select

from app.config import ConfigurationError, get_settings
from app.db.enums import ExperimentStatus, ModelTag
from app.db.models import Alert, Dataset, DriftReport, ModelVersion, RetrainJob
from app.db.session import DatabaseConnectionError, check_connection, init_db, session_scope
from app.main import create_app
from app.services.baseline import create_dataset_baseline
from app.services.drift import run_drift_check
from app.services.explain import explain_request
from app.services.ingestion import ingest_dataset
from app.services.registry import registered_model_name
from app.services.retrain import RetrainError, promote, rollback, run_retrain
from app.services.serving import attach_feedback, get_current_champion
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


def test_serve_monitor_retrain_promote_rollback(database_ready, mlflow_tmp) -> None:
    raw = load_breast_cancer(as_frame=True).frame
    features = raw.drop(columns=["target"])
    labels = raw["target"].astype(int).astype(str)
    name = f"it_mon_{uuid.uuid4().hex[:8]}"
    content = raw.to_csv(index=False).encode("utf-8")

    with session_scope() as db:
        dataset, _ = ingest_dataset(
            db, name=name, filename="bc.csv", content=content, target="target"
        )
        dataset_id = dataset.id
        file_path = Path(dataset.file_path)
        create_dataset_baseline(db, dataset_id)
    registered = registered_model_name(name)
    try:
        with session_scope() as db:
            experiment = run_training(
                db,
                dataset_id,
                TrainingOptions(models=("logistic",), cv_folds=3, tuning_enabled=False),
            )
            assert experiment.status == ExperimentStatus.DONE.value
            original_id = get_current_champion(db, dataset_id).id

        client = TestClient(create_app())
        clean_ids: list[str] = []
        for i in range(60):
            record = {k: float(v) for k, v in features.iloc[i].items()}
            response = client.post("/predict", json={"dataset_id": dataset_id, "features": record})
            assert response.status_code == 200, response.text
            clean_ids.append(response.json()["request_id"])

        shifted_ids: list[str] = []
        for i in range(60, 120):
            record = {k: float(v) for k, v in features.iloc[i].items()}
            record["mean radius"] *= 2.5
            record["mean area"] *= 2.5
            response = client.post("/predict", json={"dataset_id": dataset_id, "features": record})
            assert response.status_code == 200, response.text
            shifted_ids.append(response.json()["request_id"])

        bad = client.post(
            "/predict", json={"dataset_id": dataset_id, "features": {"mean radius": "x"}}
        )
        assert bad.status_code == 422

        with session_scope() as db:
            for request_id, index in zip(clean_ids + shifted_ids, range(120), strict=True):
                attach_feedback(db, request_id, labels.iloc[index])

        with session_scope() as db:
            report = run_drift_check(db, original_id, window_size=60)
            assert report.status in {"warning", "critical"}
            assert report.psi_json["mean radius"] > 0.25
            assert report.n_labeled == 60
            alerts_before = db.scalar(
                select(Alert.id).where(Alert.model_version == original_id).limit(1)
            )
            assert alerts_before is not None
            count_before = len(
                db.scalars(select(Alert.id).where(Alert.model_version == original_id)).all()
            )
            run_drift_check(db, original_id, window_size=60)
            count_after = len(
                db.scalars(select(Alert.id).where(Alert.model_version == original_id)).all()
            )
            assert count_after == count_before, "same alerts must not be duplicated within 24h"

        with session_scope() as db:
            explanation = explain_request(db, clean_ids[0], top_k=5)
            assert explanation["contributions"]
            assert explanation["prediction"] in {"0", "1"}

        with session_scope() as db:
            job = run_retrain(db, original_id, reason="integration test")
            assert job.status == "done", job.error_message
            assert job.decision in {"pending_confirmation", "rejected"}
            challenger_id = job.challenger_version

        with session_scope() as db:
            if job.decision == "pending_confirmation":
                promoted = promote(db, challenger_id, confirm=True)
                assert promoted.tag == ModelTag.CHAMPION.value
                assert get_current_champion(db, dataset_id).id == challenger_id
                restored = rollback(db, dataset_id)
                assert restored.id == original_id
                assert get_current_champion(db, dataset_id).id == original_id
            else:
                with pytest.raises(RetrainError):
                    promote(db, challenger_id, confirm=True)
                with pytest.raises(RetrainError):
                    rollback(db, dataset_id)
    finally:
        with session_scope() as db:
            model_ids = db.scalars(
                select(ModelVersion.id).where(ModelVersion.registered_name == registered)
            ).all()
            if model_ids:
                db.execute(
                    delete(RetrainJob).where(
                        RetrainJob.champion_version.in_(model_ids)
                        | RetrainJob.challenger_version.in_(model_ids)
                    )
                )
            db.execute(delete(DriftReport).where(DriftReport.model_version.in_(model_ids or [-1])))
            dataset = db.get(Dataset, dataset_id)
            if dataset is not None:
                db.delete(dataset)
        file_path.unlink(missing_ok=True)
        (get_settings().baselines_dir / f"{dataset_id}.json").unlink(missing_ok=True)


def test_promotion_and_rollback_path(database_ready, mlflow_tmp, monkeypatch) -> None:
    """Force the gates to pass so the promote -> rollback path is exercised end to end."""
    from app.services import retrain as retrain_module

    real_gates = retrain_module.evaluate_gates

    def passing_gates(**kwargs):
        result = real_gates(**kwargs)
        return retrain_module.GateResult(passed=True, improvement=result.improvement, reasons=[])

    monkeypatch.setattr(retrain_module, "evaluate_gates", passing_gates)

    raw = load_breast_cancer(as_frame=True).frame
    features = raw.drop(columns=["target"])
    labels = raw["target"].astype(int).astype(str)
    name = f"it_promo_{uuid.uuid4().hex[:8]}"
    content = raw.to_csv(index=False).encode("utf-8")

    with session_scope() as db:
        dataset, _ = ingest_dataset(
            db, name=name, filename="bc.csv", content=content, target="target"
        )
        dataset_id = dataset.id
        file_path = Path(dataset.file_path)
        create_dataset_baseline(db, dataset_id)
    registered = registered_model_name(name)
    try:
        with session_scope() as db:
            run_training(
                db,
                dataset_id,
                TrainingOptions(models=("logistic",), cv_folds=3, tuning_enabled=False),
            )
            original_id = get_current_champion(db, dataset_id).id

        client = TestClient(create_app())
        ids = []
        for i in range(60):
            record = {k: float(v) for k, v in features.iloc[i].items()}
            ids.append(
                client.post("/predict", json={"dataset_id": dataset_id, "features": record}).json()[
                    "request_id"
                ]
            )
        with session_scope() as db:
            for i, request_id in enumerate(ids):
                attach_feedback(db, request_id, labels.iloc[i])

        with session_scope() as db:
            job = run_retrain(db, original_id, reason="promotion path")
            assert job.status == "done", job.error_message
            assert job.decision == "pending_confirmation"
            challenger_id = job.challenger_version

        with session_scope() as db:
            with pytest.raises(RetrainError, match="confirm"):
                promote(db, challenger_id, confirm=False)
            promote(db, challenger_id, confirm=True)
            assert get_current_champion(db, dataset_id).id == challenger_id
            previous = db.get(ModelVersion, original_id)
            assert previous.tag == ModelTag.ARCHIVED.value
            assert previous.lineage_json["archived_reason"] == "superseded"

        with session_scope() as db:
            restored = rollback(db, dataset_id)
            assert restored.id == original_id
            assert get_current_champion(db, dataset_id).id == original_id
            assert db.get(ModelVersion, challenger_id).tag == ModelTag.ARCHIVED.value
    finally:
        with session_scope() as db:
            model_ids = db.scalars(
                select(ModelVersion.id).where(ModelVersion.registered_name == registered)
            ).all()
            if model_ids:
                db.execute(
                    delete(RetrainJob).where(
                        RetrainJob.champion_version.in_(model_ids)
                        | RetrainJob.challenger_version.in_(model_ids)
                    )
                )
            dataset = db.get(Dataset, dataset_id)
            if dataset is not None:
                db.delete(dataset)
        file_path.unlink(missing_ok=True)
        (get_settings().baselines_dir / f"{dataset_id}.json").unlink(missing_ok=True)
