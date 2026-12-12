"""Unit tests for M3: splits, leakage checks and train-only fitting."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from app.config import SplitConfig
from app.db.enums import TaskType
from app.services.preprocessing import (
    FeatureSchema,
    IQRWinsorizer,
    build_model_pipeline,
    build_preprocessor,
    detect_leakage,
    encode_target,
    high_cardinality_columns,
    prepare_split,
    preprocessing_fingerprint,
)

CLF = TaskType.CLASSIFICATION


def test_split_is_disjoint_complete_and_stratified(clf_frame: pd.DataFrame) -> None:
    df = clf_frame.assign(uid=np.arange(len(clf_frame), dtype=float))
    schema = FeatureSchema(numeric=("f0", "uid"), categorical=("cat",))
    y, _ = encode_target(df["target"], CLF)
    split = prepare_split(df, schema, y, CLF, SplitConfig(), random_state=42)

    ids = [set(part["uid"]) for part in (split.X_train, split.X_val, split.X_test)]
    assert ids[0].isdisjoint(ids[1]) and ids[0].isdisjoint(ids[2]) and ids[1].isdisjoint(ids[2])
    assert sum(len(i) for i in ids) == len(df)
    assert split.stratified
    assert abs(len(split.X_test) / len(df) - 0.15) < 0.02
    overall = y.mean()
    assert abs(split.y_test.mean() - overall) < 0.03


def test_id_constant_and_leaky_columns_are_handled(clf_frame: pd.DataFrame) -> None:
    df = clf_frame.copy()
    df["customer_id"] = [f"C{i:05d}" for i in range(len(df))]
    df["constant"] = 1.0
    df["leaky"] = df["target"] * 0.99 + np.random.default_rng(1).normal(0, 0.001, len(df))
    kinds = dict.fromkeys(df.columns, "numeric")
    kinds.update({"cat": "categorical", "customer_id": "categorical", "target": "categorical"})

    report = detect_leakage(df, "target", kinds, CLF)
    assert "customer_id" in report.dropped
    assert "constant" in report.dropped
    assert "leaky" in report.features.numeric
    assert any("leaky" in warning for warning in report.warnings)
    assert "target" not in report.features.columns


def test_imputer_and_winsorizer_are_fitted_on_train_only() -> None:
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"f0": rng.normal(0, 1, 300), "cat": rng.choice(["a", "b"], 300)})
    train.loc[:20, "f0"] = np.nan
    test = pd.DataFrame({"f0": [1e6, -1e6, np.nan], "cat": ["a", "b", "zzz"]})
    schema = FeatureSchema(numeric=("f0",), categorical=("cat",))

    prep = build_preprocessor(schema)
    prep.fit(train)
    num = prep.named_transformers_["num"]
    expected_median = float(np.nanmedian(train["f0"]))
    assert num.named_steps["impute"].statistics_[0] == pytest.approx(expected_median)
    assert num.named_steps["winsorize"].upper_[0] < 10

    before = num.named_steps["impute"].statistics_.copy()
    out = prep.transform(test)
    assert np.array_equal(num.named_steps["impute"].statistics_, before)
    assert out.shape == (3, 3)
    assert np.allclose(out[2, 1:], 0.0)  # unseen category -> all-zero one-hot


def test_iqr_winsorizer_clips_outliers() -> None:
    winsorizer = IQRWinsorizer().fit(np.array([[1.0], [2.0], [3.0], [4.0], [1000.0]]))
    out = winsorizer.transform(np.array([[-100.0], [2.5], [500.0]]))
    assert out[0, 0] == winsorizer.lower_[0]
    assert out[1, 0] == 2.5
    assert out[2, 0] == winsorizer.upper_[0]
    assert winsorizer.upper_[0] < 1000


def test_pipeline_pickles_and_predicts_identically(clf_frame: pd.DataFrame) -> None:
    from sklearn.linear_model import LogisticRegression

    schema = FeatureSchema(numeric=tuple(f"f{i}" for i in range(8)), categorical=("cat",))
    pipeline = build_model_pipeline(LogisticRegression(max_iter=500), build_preprocessor(schema))
    X = clf_frame[list(schema.columns)]
    y = clf_frame["target"]
    pipeline.fit(X.iloc[:400], y.iloc[:400])
    restored = pickle.loads(pickle.dumps(pipeline))
    assert (restored.predict(X.iloc[400:]) == pipeline.predict(X.iloc[400:])).all()


def test_high_cardinality_detection() -> None:
    X = pd.DataFrame({"city": [f"c{i}" for i in range(100)], "color": ["r", "g"] * 50})
    assert high_cardinality_columns(X, ("city", "color")) == ("city",)


def test_fingerprint_is_stable_and_changes_with_schema() -> None:
    a = preprocessing_fingerprint(FeatureSchema(("f0",), ("cat",)))
    b = preprocessing_fingerprint(FeatureSchema(("f0", "f1"), ("cat",)))
    assert a != b
    assert a == preprocessing_fingerprint(FeatureSchema(("f0",), ("cat",)))
