"""Unit tests for SHAP explanations on small synthetic models (no database)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from app.db.enums import TaskType
from app.services.explain import ExplainError, explain_record
from app.services.preprocessing import FeatureSchema, build_model_pipeline, build_preprocessor

SCHEMA = FeatureSchema(numeric=("f0", "f1"), categorical=("cat",))


@pytest.fixture()
def data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "f0": rng.normal(size=300),
            "f1": rng.normal(size=300),
            "cat": rng.choice(["a", "b"], size=300),
        }
    )
    y = pd.Series((X["f0"] + 0.5 * (X["cat"] == "a") > 0).astype(int))
    return X, y


def _record() -> dict[str, object]:
    return {"f0": 1.2, "f1": -0.4, "cat": "a"}


@pytest.mark.parametrize(
    ("algo", "estimator", "method"),
    [
        ("random_forest", RandomForestClassifier(n_estimators=50, random_state=0), "tree"),
        ("logistic", LogisticRegression(max_iter=500), "linear"),
    ],
)
def test_contributions_add_up_to_model_output(data, algo, estimator, method) -> None:
    X, y = data
    pipeline = build_model_pipeline(estimator, build_preprocessor(SCHEMA)).fit(X, y)
    result = explain_record(
        algo=algo,
        task=TaskType.CLASSIFICATION,
        pipeline=pipeline,
        schema=SCHEMA,
        record=_record(),
        background=X,
        top_k=10,
    )
    assert result["method"] == method
    features = {c["feature"] for c in result["contributions"]}
    assert features == {"f0", "f1", "cat"}
    total = sum(c["contribution"] for c in result["contributions"])
    assert total == pytest.approx(result["output_value"] - result["base_value"], abs=1e-3)
    assert len(result["summary"]) == len(result["contributions"])
    assert 0.0 <= result["probability"] <= 1.0


def test_top_k_limits_the_list(data) -> None:
    X, y = data
    pipeline = build_model_pipeline(
        LogisticRegression(max_iter=500), build_preprocessor(SCHEMA)
    ).fit(X, y)
    result = explain_record(
        algo="logistic",
        task=TaskType.CLASSIFICATION,
        pipeline=pipeline,
        schema=SCHEMA,
        record=_record(),
        background=X,
        top_k=1,
    )
    assert len(result["contributions"]) == 1


def test_unknown_algorithm_is_rejected(data) -> None:
    X, y = data
    pipeline = build_model_pipeline(
        LogisticRegression(max_iter=500), build_preprocessor(SCHEMA)
    ).fit(X, y)
    with pytest.raises(ExplainError):
        explain_record(
            algo="svm",
            task=TaskType.CLASSIFICATION,
            pipeline=pipeline,
            schema=SCHEMA,
            record=_record(),
            background=X,
        )
