"""Feature helpers shared by serving, drift and explanations. No database access here."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from app.services.preprocessing import FeatureSchema


class FeatureFrameError(ValueError):
    """A record does not match the model's feature schema. Safe to show to API users."""


def _to_number(value: Any, column: str) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise FeatureFrameError(f"Feature '{column}' must be numeric, got {value!r}.") from exc


def _to_category(value: Any) -> Any:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    return str(value)


def build_feature_frame(
    records: Sequence[Mapping[str, Any]], schema: FeatureSchema
) -> tuple[pd.DataFrame, list[list[str]]]:
    """Turn JSON-like records into a DataFrame in the training schema's column order.

    Missing features become NaN (the pipeline imputes them) and are reported as warnings.
    Unknown keys are ignored. Raises FeatureFrameError on wrong types or empty records.
    """
    rows: list[dict[str, Any]] = []
    warnings: list[list[str]] = []
    expected = set(schema.columns)
    for record in records:
        if not record:
            raise FeatureFrameError("Empty feature record.")
        if not any(column in record for column in schema.columns):
            raise FeatureFrameError("None of the model's features were provided.")
        row: dict[str, Any] = {}
        record_warnings: list[str] = []
        for column in schema.numeric:
            if column not in record:
                record_warnings.append(f"Missing feature '{column}' was imputed.")
            row[column] = _to_number(record.get(column), column)
        for column in schema.categorical:
            if column not in record:
                record_warnings.append(f"Missing feature '{column}' was imputed.")
            row[column] = _to_category(record.get(column))
        unknown = sorted(set(record) - expected)
        if unknown:
            record_warnings.append(f"Ignored unknown fields: {', '.join(unknown)}.")
        rows.append(row)
        warnings.append(record_warnings)
    frame = pd.DataFrame(rows, columns=list(schema.columns))
    return frame, warnings


def raw_feature_of(name: str, raw_columns: Sequence[str]) -> str:
    """Map a transformed feature name (e.g. one-hot ``city_Pune``) back to its raw column."""
    if name in raw_columns:
        return name
    matches = [column for column in raw_columns if name.startswith(f"{column}_")]
    return max(matches, key=len) if matches else name


def _model_importance(model: Any) -> np.ndarray | None:
    """Global importance of the final estimator, if it exposes one."""
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_, dtype=float)
    if hasattr(model, "coef_"):
        coef = np.abs(np.atleast_2d(np.asarray(model.coef_, dtype=float)))
        return coef.mean(axis=0)
    return None


def feature_importance_by_raw(pipeline: Pipeline, schema: FeatureSchema) -> dict[str, float]:
    """Share of model importance per RAW feature (sums to 1).

    Used to rank features for the drift score (top-N by importance). Falls back to equal
    weights when the model exposes no importance.
    """
    raw_columns = list(schema.columns)
    equal = dict.fromkeys(raw_columns, 1.0 / len(raw_columns))
    prep = pipeline.named_steps["prep"]
    names = [str(n) for n in prep.get_feature_names_out()]
    importance = _model_importance(pipeline.named_steps["model"])
    if importance is None or not names or len(importance) != len(names):
        return equal
    totals: dict[str, float] = defaultdict(float)
    for name, value in zip(names, importance, strict=True):
        totals[raw_feature_of(name, raw_columns)] += float(value)
    for column in raw_columns:
        totals.setdefault(column, 0.0)
    grand_total = sum(totals.values())
    if grand_total <= 0:
        return equal
    return {column: totals[column] / grand_total for column in raw_columns}
