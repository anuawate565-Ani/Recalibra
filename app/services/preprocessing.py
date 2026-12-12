"""M3 - Leakage-safe preprocessing: leakage checks, train/val/test split and sklearn pipelines.

Golden rule: anything that LEARNS from data (medians, winsorizing bounds, scaling
statistics, category lists) is fitted inside the Pipeline, and the Pipeline is only
ever fitted on the TRAIN part of the data. CV folds clone the pipeline, so each fold
also fits its own preprocessing on its own training part.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from app.config import SplitConfig
from app.db.enums import TaskType
from app.utils.logger import get_logger

logger = get_logger(__name__)

ID_UNIQUE_RATIO = 0.95
LEAKAGE_CORRELATION = 0.98
HIGH_CARDINALITY = 50
ID_NAME_PATTERN = re.compile(r"(^|[_\s])(id|uuid|index|row_?id)($|[_\s])", re.IGNORECASE)


@dataclass(frozen=True)
class FeatureSchema:
    """Ordered feature names, split by kind. The target is never a feature."""

    numeric: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()

    @property
    def columns(self) -> tuple[str, ...]:
        """All feature columns: numeric first, then categorical."""
        return self.numeric + self.categorical


@dataclass
class LeakageReport:
    """Result of the automatic leakage checks."""

    features: FeatureSchema
    dropped: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class SplitData:
    """Train / validation / test partitions. The test part is locked until final scoring."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    stratified: bool

    @property
    def sizes(self) -> dict[str, int]:
        """Row counts per partition."""
        return {"train": len(self.X_train), "val": len(self.X_val), "test": len(self.X_test)}


class IQRWinsorizer(BaseEstimator, TransformerMixin):
    """Clip values to ``[Q1 - k*IQR, Q3 + k*IQR]``. Bounds are learned in ``fit`` only."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X: Any, y: Any = None) -> IQRWinsorizer:
        """Learn the clipping bounds from the data it is given (training data in practice)."""
        values = np.asarray(X, dtype=float)
        q1 = np.percentile(values, 25, axis=0)
        q3 = np.percentile(values, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Clip values into the learned bounds."""
        values = np.asarray(X, dtype=float)
        return np.clip(values, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Feature names are unchanged by clipping."""
        if input_features is None:
            return np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)


def _to_object_with_nan(values: Any) -> pd.DataFrame:
    """Make categorical values uniform (strings or NaN) so imputers and encoders behave."""
    frame = pd.DataFrame(values)
    return frame.astype(object).where(frame.notna(), np.nan)


def _normalizer() -> FunctionTransformer:
    return FunctionTransformer(_to_object_with_nan, feature_names_out="one-to-one")


def encode_target(target: pd.Series, task: TaskType) -> tuple[np.ndarray, dict[str, int] | None]:
    """Turn the target into a numeric array.

    Classification labels are mapped to 0..k-1 in sorted order; the mapping is returned so
    predictions can be translated back. Regression targets are returned as float.
    """
    if task is TaskType.REGRESSION:
        return target.astype(float).to_numpy(), None
    classes = sorted(target.dropna().unique(), key=str)
    mapping = {str(label): index for index, label in enumerate(classes)}
    encoded = target.map(lambda value: mapping[str(value)]).to_numpy(dtype=int)
    return encoded, mapping


def detect_leakage(
    df: pd.DataFrame, target: str, kinds: dict[str, str], task: TaskType
) -> LeakageReport:
    """Decide which columns may be features and warn about likely leakage.

    Drops: constant columns, date and free-text columns, ID-like columns.
    Warns: numeric feature with |correlation| >= 0.98 with the target.
    """
    dropped: dict[str, str] = {}
    warnings_list: list[str] = []
    numeric: list[str] = []
    categorical: list[str] = []
    y_encoded, _ = encode_target(df[target], task)
    y_series = pd.Series(y_encoded, index=df.index)

    for col in df.columns:
        if col == target:
            continue
        kind = kinds.get(col, "categorical")
        series = df[col]
        if series.dropna().nunique() <= 1:
            dropped[col] = "constant column (one value or all missing)"
            continue
        if kind in {"datetime", "text"}:
            reason = (
                "date column: extract numeric parts first (year, month, ...)"
                if kind == "datetime"
                else "free text column"
            )
            dropped[col] = reason
            warnings_list.append(f"'{col}' dropped: {reason}.")
            continue
        ratio = series.nunique(dropna=True) / max(1, int(series.notna().sum()))
        looks_like_id = bool(ID_NAME_PATTERN.search(col))
        if ratio > ID_UNIQUE_RATIO and (kind == "categorical" or looks_like_id):
            dropped[col] = "ID-like column (almost unique per row)"
            warnings_list.append(f"'{col}' looks like an ID and was dropped.")
            continue
        if kind == "numeric":
            corr = series.corr(y_series)
            if corr is not None and not np.isnan(corr) and abs(corr) >= LEAKAGE_CORRELATION:
                warnings_list.append(
                    f"'{col}' has correlation {abs(corr):.3f} with the target: check for leakage."
                )
            numeric.append(col)
        else:
            categorical.append(col)

    if not numeric and not categorical:
        warnings_list.append("No usable feature columns remain after leakage checks.")
    schema = FeatureSchema(numeric=tuple(numeric), categorical=tuple(categorical))
    return LeakageReport(features=schema, dropped=dropped, warnings=warnings_list)


def high_cardinality_columns(X: pd.DataFrame, categorical: tuple[str, ...]) -> tuple[str, ...]:
    """Categorical columns with many levels; these use ordinal instead of one-hot encoding."""
    return tuple(c for c in categorical if X[c].nunique(dropna=True) > HIGH_CARDINALITY)


def _min_class_count(y: np.ndarray) -> int:
    _, counts = np.unique(y, return_counts=True)
    return int(counts.min())


def _split(
    X: Any, y: np.ndarray, test_size: float, seed: int, stratify: bool
) -> tuple[Any, Any, Any, Any]:
    """Split with stratification when possible; fall back to a plain split if sklearn refuses."""
    try:
        return train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y if stratify else None
        )
    except ValueError as exc:
        logger.warning("Stratified split failed (%s); using a plain random split.", exc)
        return train_test_split(X, y, test_size=test_size, random_state=seed)


def prepare_split(
    df: pd.DataFrame,
    schema: FeatureSchema,
    y: np.ndarray,
    task: TaskType,
    cfg: SplitConfig,
    random_state: int,
) -> SplitData:
    """Split into train / validation / test (stratified for classification when possible)."""
    X = df[list(schema.columns)].reset_index(drop=True)
    y_arr = np.asarray(y)
    wants_stratify = task is TaskType.CLASSIFICATION and cfg.stratify
    stratified = wants_stratify and _min_class_count(y_arr) >= 3
    if wants_stratify and not stratified:
        logger.warning("Some class has fewer than 3 rows; split is not stratified.")

    X_rest, X_test, y_rest, y_test = _split(X, y_arr, cfg.test_size, random_state, stratified)
    val_relative = cfg.val_size / (1.0 - cfg.test_size)
    X_train, X_val, y_train, y_val = _split(
        X_rest.reset_index(drop=True), y_rest, val_relative, random_state, stratified
    )
    return SplitData(
        X_train=X_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=np.asarray(y_train),
        y_val=np.asarray(y_val),
        y_test=np.asarray(y_test),
        stratified=stratified,
    )


def build_preprocessor(
    schema: FeatureSchema,
    high_cardinality: tuple[str, ...] = (),
    *,
    winsorize: bool = True,
    scaler: str = "robust",
) -> ColumnTransformer:
    """Build the (unfitted) preprocessing block.

    Numeric:     median impute -> IQR winsorize (optional) -> RobustScaler/StandardScaler
    Categorical: most-frequent impute -> OneHot (ignore unseen) or Ordinal (high cardinality)
    """
    if scaler not in {"robust", "standard"}:
        raise ValueError("scaler must be 'robust' or 'standard'.")
    numeric_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if winsorize:
        numeric_steps.append(("winsorize", IQRWinsorizer()))
    numeric_steps.append(("scale", RobustScaler() if scaler == "robust" else StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = []
    if schema.numeric:
        transformers.append(("num", Pipeline(numeric_steps), list(schema.numeric)))

    low_card = [c for c in schema.categorical if c not in high_cardinality]
    high_card = [c for c in schema.categorical if c in high_cardinality]
    if low_card:
        transformers.append(
            (
                "cat_onehot",
                Pipeline(
                    [
                        ("normalize", _normalizer()),
                        (
                            "impute",
                            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                        ),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                low_card,
            )
        )
    if high_card:
        transformers.append(
            (
                "cat_ordinal",
                Pipeline(
                    [
                        ("normalize", _normalizer()),
                        (
                            "impute",
                            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                        ),
                        (
                            "encode",
                            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                        ),
                    ]
                ),
                high_card,
            )
        )
    if not transformers:
        raise ValueError("Schema has no feature columns to preprocess.")
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_model_pipeline(estimator: Any, preprocessor: ColumnTransformer) -> Pipeline:
    """Pipeline with the blueprint layout: ``prep`` then ``model``."""
    return Pipeline([("prep", preprocessor), ("model", estimator)])


def preprocessing_fingerprint(
    schema: FeatureSchema,
    high_cardinality: tuple[str, ...] = (),
    *,
    winsorize: bool = True,
    scaler: str = "robust",
) -> str:
    """Stable hash of the preprocessing configuration, stored in model lineage."""
    payload = {
        "numeric": list(schema.numeric),
        "categorical": list(schema.categorical),
        "high_cardinality": sorted(high_cardinality),
        "winsorize": winsorize,
        "scaler": scaler,
        "impute": {"numeric": "median", "categorical": "most_frequent"},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
