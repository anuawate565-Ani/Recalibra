"""Unit tests for the MLflow wrapper, using a temporary SQLite tracking store."""

from __future__ import annotations

import numpy as np
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.services.registry import (
    REGISTRY_TAG_KEY,
    configure_mlflow,
    current_git_commit,
    log_candidate_run,
    register_model_version,
    registered_model_name,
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
