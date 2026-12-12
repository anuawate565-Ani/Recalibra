"""Unit tests for M2 baseline statistics."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from app.config import SplitConfig
from app.db.enums import TaskType
from app.services.baseline import bin_edges_from, bin_proportions, build_baseline_payload
from app.services.preprocessing import FeatureSchema, SplitData, encode_target, prepare_split

CLF = TaskType.CLASSIFICATION


def test_bin_proportions_sum_to_one_and_are_balanced_on_uniform_data() -> None:
    values = np.linspace(0, 1, 1000)
    edges = bin_edges_from(values)
    props = bin_proportions(values, edges)
    assert props.sum() == pytest.approx(1.0)
    assert len(props) == 10
    assert np.allclose(props, 0.1, atol=0.01)


def test_bin_proportions_ignore_nan_and_handle_constant_values() -> None:
    edges = bin_edges_from(np.array([1.0, 1.0, 1.0]))
    props = bin_proportions(np.array([1.0, 1.0, np.nan, 1.0]), edges)
    assert props.sum() == pytest.approx(1.0)


def test_baseline_uses_only_training_rows() -> None:
    schema = FeatureSchema(numeric=("f0",), categorical=("cat",))
    train = pd.DataFrame({"f0": np.linspace(0, 1, 200), "cat": ["a", "b"] * 100})
    other = pd.DataFrame({"f0": [1e6] * 20, "cat": ["zzz"] * 20})
    split = SplitData(
        X_train=train,
        X_val=other,
        X_test=other,
        y_train=np.array([0, 1] * 100),
        y_val=np.zeros(20, dtype=int),
        y_test=np.zeros(20, dtype=int),
        stratified=True,
    )
    payload = build_baseline_payload(split, schema, CLF, {"0": 0, "1": 1}, dropped={}, warnings=[])
    assert payload["features"]["f0"]["max"] <= 1.0
    assert "zzz" not in payload["features"]["cat"]["categories"]


def test_full_payload_is_strict_json(clf_frame: pd.DataFrame) -> None:
    schema = FeatureSchema(numeric=tuple(f"f{i}" for i in range(8)), categorical=("cat",))
    y, mapping = encode_target(clf_frame["target"], CLF)
    split = prepare_split(clf_frame, schema, y, CLF, SplitConfig(), 42)
    payload = build_baseline_payload(split, schema, CLF, mapping, dropped={}, warnings=[])
    json.dumps(payload, allow_nan=False)
    assert payload["split"]["train"] == len(split.X_train)
    assert set(payload["target"]["class_proportions"]) == {"0", "1"}
    assert payload["features"]["f1"]["missing_pct"] > 0
