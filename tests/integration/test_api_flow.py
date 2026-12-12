"""Full HTTP journey through every Phase 4 route, on the real PostgreSQL database.

FastAPI's TestClient runs BackgroundTasks before a request returns, so training and
retraining finish inside the test. Everything the test creates is deleted at the end.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer
from sqlalchemy import delete, select

from app.config import ConfigurationError, get_settings
from app.db.models import Dataset, DriftReport, ModelVersion, RetrainJob
from app.db.session import DatabaseConnectionError, check_connection, init_db, session_scope
from app.main import create_app
from app.services.registry import registered_model_name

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


def test_every_phase4_route_end_to_end(database_ready, mlflow_tmp) -> None:
    client = TestClient(create_app())
    raw = load_breast_cancer(as_frame=True).frame
    csv_bytes = raw.to_csv(index=False).encode("utf-8")
    name = f"api_{uuid.uuid4().hex[:8]}"

    # 1. Upload and overview
    uploaded = client.post(
        "/datasets",
        files={"file": ("bc.csv", csv_bytes, "text/csv")},
        data={"name": name, "target": "target"},
    )
    assert uploaded.status_code == 201, uploaded.text
    dataset_id = uploaded.json()["id"]
    assert uploaded.json()["task_type"] == "classification"
    file_path = Path(get_settings().datasets_dir / f"{dataset_id}.parquet")
    registered = registered_model_name(name)
    try:
        preview = client.get(f"/datasets/{dataset_id}/preview", params={"rows": 5}).json()
        assert len(preview["rows"]) == 5
        assert (
            client.post(
                "/datasets",
                files={"file": ("x.csv", b"", "text/csv")},
                data={"name": "x", "target": "t"},
            ).status_code
            == 422
        )

        # 2. Training (background task runs inside the request in tests)
        queued = client.post(
            "/experiments",
            json={
                "dataset_id": dataset_id,
                "models": ["logistic"],
                "cv_folds": 3,
                "tuning_enabled": False,
            },
        )
        assert queued.status_code == 202
        experiments = client.get("/experiments", params={"dataset_id": dataset_id}).json()
        assert experiments[0]["status"] == "done", experiments[0]
        board = client.get("/leaderboard", params={"dataset_id": dataset_id}).json()
        champion = next(row for row in board if row["tag"] == "champion")
        champion_id = champion["version_id"]

        # 3. Model detail
        detail = client.get(f"/models/{champion_id}").json()
        assert len(detail["feature_importance"]) == 30
        assert detail["lineage"]["dataset_id"] == dataset_id

        # 4. Prediction paths
        single = client.post(
            "/predict",
            json={
                "dataset_id": dataset_id,
                "features": {k: float(v) for k, v in raw.iloc[0].drop("target").items()},
            },
        )
        assert single.status_code == 200
        batch = client.post(
            "/predict/batch",
            json={
                "dataset_id": dataset_id,
                "records": [{"mean radius": 14.0}, {"mean radius": 20.0}],
            },
        )
        assert batch.status_code == 200 and len(batch.json()["items"]) == 2

        # 5. Simulator: normal then drifted traffic with feedback
        normal = client.post(
            "/simulator/traffic",
            json={
                "dataset_id": dataset_id,
                "n": 120,
                "drifted": False,
                "feedback_rate": 0.6,
                "seed": 1,
            },
        )
        assert normal.status_code == 200 and normal.json()["sent"] == 120
        drifted = client.post(
            "/simulator/traffic",
            json={
                "dataset_id": dataset_id,
                "n": 120,
                "drifted": True,
                "drift_factor": 2.5,
                "feedback_rate": 0.6,
                "seed": 2,
            },
        )
        assert drifted.status_code == 200 and drifted.json()["feedback_stored"] > 0

        # 6. Monitoring
        check = client.post(f"/monitor/{dataset_id}/check", params={"window": 120})
        assert check.status_code == 200, check.text
        report = check.json()
        assert report["status"] in {"healthy", "warning", "critical"}
        assert report["psi"]["mean radius"] is not None
        summary = client.get(f"/monitor/{dataset_id}/summary").json()
        assert summary["champion_version_id"] == champion_id
        assert summary["predictions_total"] >= 240
        assert len(client.get(f"/monitor/{dataset_id}/reports").json()) >= 1
        events = client.get(f"/monitor/{dataset_id}/events").json()
        assert any(e["kind"] == "drift" for e in events)

        # 7. Alerts and retrain (sync in tests)
        alerts = client.get("/alerts", params={"dataset_id": dataset_id, "open_only": False}).json()
        if alerts:
            resolved = client.post(f"/alerts/{alerts[0]['id']}/resolve")
            assert resolved.json()["resolved_at"] is not None
        retrain_queued = client.post(
            "/retrain", json={"dataset_id": dataset_id, "reason": "api test"}
        )
        assert retrain_queued.status_code == 202
        jobs = client.get("/retrain/jobs", params={"dataset_id": dataset_id}).json()
        assert jobs[0]["status"] in {"done", "failed"}, jobs[0]
        job = jobs[0]

        # 8. Human-in-the-loop promotion
        if job["decision"] == "pending_confirmation":
            refused = client.post(
                f"/models/{job['challenger_version']}/promote", json={"confirm": False}
            )
            assert refused.status_code == 400
            promoted = client.post(
                f"/models/{job['challenger_version']}/promote", json={"confirm": True}
            )
            assert promoted.status_code == 200 and promoted.json()["tag"] == "champion"
            restored = client.post(f"/datasets/{dataset_id}/rollback")
            assert restored.status_code == 200
            assert restored.json()["restored_version_id"] == champion_id
        else:
            assert client.post(
                f"/models/{job['challenger_version']}/promote", json={"confirm": True}
            ).status_code in {409, 400}

        # 9. Explanations and system status
        recent = client.get(
            "/predictions/recent", params={"dataset_id": dataset_id, "limit": 3}
        ).json()
        explanation = client.get(f"/explain/{recent[0]['request_id']}", params={"top_k": 5}).json()
        assert explanation["contributions"] and explanation["summary"]
        status = client.get("/system/status").json()
        assert status["database"] == "ok"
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
                db.execute(delete(DriftReport).where(DriftReport.model_version.in_(model_ids)))
            dataset = db.get(Dataset, dataset_id)
            if dataset is not None:
                db.delete(dataset)
        file_path.unlink(missing_ok=True)
        (get_settings().baselines_dir / f"{dataset_id}.json").unlink(missing_ok=True)
