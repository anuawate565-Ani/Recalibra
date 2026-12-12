"""Unit tests for turning JSON records into model-ready frames."""

from __future__ import annotations

import math

import pytest

from app.services.features import FeatureFrameError, build_feature_frame
from app.services.preprocessing import FeatureSchema

SCHEMA = FeatureSchema(numeric=("age", "income"), categorical=("city",))


def test_frame_follows_schema_order_and_types() -> None:
    frame, warnings = build_feature_frame([{"city": "Pune", "income": 1000, "age": "31"}], SCHEMA)
    assert list(frame.columns) == ["age", "income", "city"]
    assert frame.loc[0, "age"] == 31.0
    assert frame.loc[0, "city"] == "Pune"
    assert warnings == [[]]


def test_missing_feature_becomes_nan_with_warning() -> None:
    frame, warnings = build_feature_frame([{"age": 40, "city": "Delhi"}], SCHEMA)
    assert math.isnan(frame.loc[0, "income"])
    assert any("income" in w for w in warnings[0])


def test_unknown_fields_are_ignored_and_reported() -> None:
    frame, warnings = build_feature_frame(
        [{"age": 40, "income": 5, "city": "X", "secret": 1}], SCHEMA
    )
    assert "secret" not in frame.columns
    assert any("secret" in w for w in warnings[0])


def test_non_numeric_value_is_rejected() -> None:
    with pytest.raises(FeatureFrameError, match="must be numeric"):
        build_feature_frame([{"age": "old", "income": 1, "city": "X"}], SCHEMA)


def test_none_of_the_features_is_rejected() -> None:
    with pytest.raises(FeatureFrameError):
        build_feature_frame([{"nothing": 1}], SCHEMA)


def test_numeric_categorical_value_is_stored_as_text() -> None:
    frame, _ = build_feature_frame([{"age": 1, "income": 2, "city": 560001}], SCHEMA)
    assert frame.loc[0, "city"] == "560001"
