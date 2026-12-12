"""Unit tests for the MLflow wrapper, using a temporary SQLite tracking store."""

from __future__ import annotations

import mlflow
import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.config import ConfigurationError, Settings
from app.services import registry as registry_module
from app.services.registry import (
    REGISTRY_TAG_KEY,
    configure_mlflow,
    current_git_commit,
    log_candidate_run,
    register_model_version,
    registered_model_name,
    resolve_mlflow_tracking_uri,
    set_registry_tag,
)


def test_registered_model_name_is_slugged() -> None:
    assert registered_model_name("Breast Cancer (v2)!") == "recalibra_breast_cancer_v2"


def test_run_is_logged_registered_and_tagged(tmp_path) -> None:
    configure_mlflow(f"sqlite:///{tmp_path / 'mlflow.db'}")
    X = np.random.default_rng(0).normal(size=(60, 3))
    y = (X[:, 0] > 0).astype(int)
    pipeline = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)

    run_id, model_uri = log_candidate_run(
        run_name="unit-test-run",
        pipeline=pipeline,
        params={"C": 1.0},
        metrics={"val_roc_auc": 0.9},
        tags={"algo": "logistic"},
        artifact_paths=[],
    )
    name = registered_model_name("pytest_registry")
    version = register_model_version(model_uri, name)
    set_registry_tag(name, version, "champion")

    assert run_id
    assert version >= 1
    stored = MlflowClient().get_model_version(name, str(version))
    assert stored.tags[REGISTRY_TAG_KEY] == "champion"
    assert isinstance(current_git_commit(), (str, type(None)))


def test_resolve_mlflow_uri_prefers_env_then_database_url_then_tmp(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    db_url = "postgresql+psycopg://user:secret@db.example.com:5432/postgres?sslmode=require"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:////tmp/from-env.db")
    assert resolve_mlflow_tracking_uri() == "sqlite:////tmp/from-env.db"
    assert resolve_mlflow_tracking_uri("sqlite:////tmp/explicit.db") == "sqlite:////tmp/explicit.db"

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(
        registry_module,
        "get_settings",
        lambda: Settings(_env_file=None, database_url=db_url),  # type: ignore[arg-type]
    )
    assert resolve_mlflow_tracking_uri() == db_url

    def _raise_config_error():
        raise ConfigurationError("no .env")

    monkeypatch.setattr(registry_module, "get_settings", _raise_config_error)
    assert resolve_mlflow_tracking_uri() == db_url

    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert resolve_mlflow_tracking_uri() == "sqlite:////tmp/mlflow.db"

    # Verify configure_mlflow applies the resolved URI (using tmp_path so /tmp stays clean)
    tmp_uri = f"sqlite:///{tmp_path / 'resolved.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tmp_uri)
    configure_mlflow()
    assert mlflow.get_tracking_uri() == tmp_uri
