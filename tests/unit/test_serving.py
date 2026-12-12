"""Unit tests for model serving resilience against missing MLflow models."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from mlflow.exceptions import MlflowException
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.services import serving as serving_module
from app.services.registry import configure_mlflow, log_candidate_run
from app.services.serving import (
    ModelArtifactError,
    ModelNotFoundError,
    is_missing_model_error,
    load_pipeline,
)


@pytest.fixture(autouse=True)
def _clear_model_cache():
    serving_module._MODEL_CACHE.clear()
    yield
    serving_module._MODEL_CACHE.clear()


def test_load_pipeline_raises_model_artifact_error_when_missing_from_mlflow(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    uri = f"sqlite:///{tmp_path / 'empty_mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    configure_mlflow(uri)

    stale_mv = SimpleNamespace(
        registered_name="recalibra_missing_after_restart",
        version=1,
        mlflow_run_id="nonexistent_run_id",
    )
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ModelArtifactError, match="recalibra_missing_after_restart"),
    ):
        load_pipeline(stale_mv)  # type: ignore[arg-type]

    assert any(record.levelno == logging.WARNING for record in caplog.records)
    assert ("recalibra_missing_after_restart", 1) not in serving_module._MODEL_CACHE


def test_load_pipeline_falls_back_to_run_uri_when_registered_entry_missing(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    configure_mlflow(uri)

    X = np.random.default_rng(1).normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    pipeline = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    run_id, _ = log_candidate_run(
        run_name="run-without-registration",
        pipeline=pipeline,
        params={"C": 1.0},
        metrics={"val_roc_auc": 0.9},
        tags={"algo": "logistic"},
        artifact_paths=[],
    )

    mv = SimpleNamespace(
        registered_name="recalibra_unregistered",
        version=1,
        mlflow_run_id=run_id,
    )
    with caplog.at_level(logging.WARNING):
        loaded = load_pipeline(mv)  # type: ignore[arg-type]

    assert loaded.predict(X[:2]).shape == (2,)
    assert any("run artifact fallback" in record.message for record in caplog.records)


def test_is_missing_model_error_classification() -> None:
    assert is_missing_model_error(ModelArtifactError("missing"))
    assert is_missing_model_error(ModelNotFoundError("missing"))
    assert is_missing_model_error(
        MlflowException("Registered Model not found", error_code="RESOURCE_DOES_NOT_EXIST")
    )
    assert is_missing_model_error(MlflowException("Model Version (name=x, version=1) not found"))
    assert not is_missing_model_error(MlflowException("database connection lost"))
    assert not is_missing_model_error(RuntimeError("generic error"))
