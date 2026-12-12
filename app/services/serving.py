"""M6 - Model serving: load the champion, score records and log every prediction.

Every prediction is written to ``predictions_log``. That table is the raw material for
drift monitoring (M7), and ground truth arrives later through ``attach_feedback``.

Convention for ``predictions_log``:
* ``prediction``: label index for classification (0..k-1), the value for regression.
* ``probability``: positive-class probability (binary) or top probability (multiclass).
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from sklearn.pipeline import Pipeline
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.enums import ModelTag, TaskType
from app.db.models import Dataset, ModelVersion, PredictionLog
from app.services.features import build_feature_frame
from app.services.preprocessing import FeatureSchema
from app.services.registry import MODEL_ARTIFACT_PATH, configure_mlflow, registered_model_name
from app.utils.logger import get_logger

logger = get_logger(__name__)

_MODEL_CACHE: dict[tuple[str, int], Pipeline] = {}


class ServingError(RuntimeError):
    """A prediction or feedback request cannot be served. Safe to show to API users."""


class ModelArtifactError(RuntimeError):
    """The model exists in the database but its file cannot be loaded from MLflow (HTTP 503)."""


class ModelNotFoundError(ServingError):
    """The requested dataset, model version or request id does not exist."""


def is_missing_model_error(exc: BaseException) -> bool:
    """Return True when ``exc`` indicates a model, version or artifact is missing."""
    if isinstance(exc, (ModelArtifactError, ModelNotFoundError)):
        return True
    if isinstance(exc, MlflowException):
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return True
        message = str(exc).lower()
        return any(
            token in message
            for token in ("not found", "does not exist", "registered model", "model version")
        )
    return False


@dataclass
class ChampionContext:
    """Everything needed to score or monitor one model version."""

    model_version: ModelVersion
    dataset: Dataset
    schema: FeatureSchema
    task: TaskType
    label_mapping: dict[str, int] | None
    pipeline: Pipeline

    @property
    def inverse_labels(self) -> dict[int, str]:
        """Label index -> original label text (classification only)."""
        if not self.label_mapping:
            return {}
        return {index: label for label, index in self.label_mapping.items()}


@dataclass(frozen=True)
class PredictionOutput:
    """Result of one scored record."""

    request_id: str
    model_version_id: int
    algo: str
    prediction: str | float
    probability: float | None
    latency_ms: float
    warnings: tuple[str, ...]


def schema_from_lineage(mv: ModelVersion) -> FeatureSchema:
    """Feature schema the model was trained with (stored in lineage)."""
    features = mv.lineage_json["features"]
    return FeatureSchema(
        numeric=tuple(features["numeric"]), categorical=tuple(features["categorical"])
    )


def load_pipeline(mv: ModelVersion) -> Pipeline:
    """Load a registered model version from MLflow (cached per name and version).

    Only load models from your own tracking store: MLflow stores them with cloudpickle.
    Falls back to the run artifact URI if the registered model entry is missing, and
    raises :class:`ModelArtifactError` when the model cannot be loaded.
    """
    key = (mv.registered_name, mv.version)
    if key not in _MODEL_CACHE:
        configure_mlflow()
        uri = f"models:/{mv.registered_name}/{mv.version}"
        logger.info("Loading model from registry", extra={"uri": uri})
        try:
            _MODEL_CACHE[key] = mlflow.sklearn.load_model(uri)
        except Exception as exc:  # MLflow raises many types for missing or corrupt artifacts
            run_id = (getattr(mv, "mlflow_run_id", None) or "").strip()
            if run_id and is_missing_model_error(exc):
                fallback_uri = f"runs:/{run_id}/{MODEL_ARTIFACT_PATH}"
                logger.warning(
                    "Registered model version missing in MLflow; trying run artifact fallback",
                    extra={
                        "registered_name": mv.registered_name,
                        "version": mv.version,
                        "uri": uri,
                        "fallback_uri": fallback_uri,
                    },
                )
                try:
                    _MODEL_CACHE[key] = mlflow.sklearn.load_model(fallback_uri)
                    return _MODEL_CACHE[key]
                except Exception as fallback_exc:
                    exc = fallback_exc
            logger.warning(
                "Model could not be loaded from MLflow store",
                extra={
                    "registered_name": mv.registered_name,
                    "version": mv.version,
                    "uri": uri,
                    "error": str(exc),
                },
            )
            raise ModelArtifactError(
                f"Model {mv.registered_name} v{mv.version} could not be loaded "
                "from the MLflow store."
            ) from exc
    return _MODEL_CACHE[key]


def load_context(db: Session, model_version_id: int) -> ChampionContext:
    """Load a model version together with its dataset, schema and pipeline."""
    mv = db.get(ModelVersion, model_version_id)
    if mv is None:
        raise ModelNotFoundError(f"Model version {model_version_id} not found.")
    dataset = db.get(Dataset, int(mv.lineage_json["dataset_id"]))
    if dataset is None:
        raise ModelNotFoundError("The dataset of this model version no longer exists.")
    return ChampionContext(
        model_version=mv,
        dataset=dataset,
        schema=schema_from_lineage(mv),
        task=TaskType(dataset.task_type),
        label_mapping=mv.lineage_json.get("label_mapping"),
        pipeline=load_pipeline(mv),
    )


def get_current_champion(db: Session, dataset_id: int) -> ModelVersion:
    """The model version tagged ``champion`` for this dataset's registry name."""
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise ModelNotFoundError(f"Dataset {dataset_id} not found.")
    champion = db.scalar(
        select(ModelVersion)
        .where(
            ModelVersion.registered_name == registered_model_name(dataset.name),
            ModelVersion.tag == ModelTag.CHAMPION.value,
        )
        .limit(1)
    )
    if champion is None:
        raise ModelNotFoundError("No champion model yet. Train this dataset first.")
    return champion


def _json_value(value: Any) -> Any:
    """Make one value JSON-safe (numpy types, NaN and pandas NA become plain values or None)."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, str):
        return value
    return str(value)


def _record_to_json(record: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _json_value(value) for key, value in record.items()}


def score_records(
    db: Session, ctx: ChampionContext, records: Sequence[Mapping[str, Any]]
) -> list[PredictionOutput]:
    """Score records with the model and add one ``predictions_log`` row per record.

    The caller decides when to commit.
    """
    frame, warnings = build_feature_frame(records, ctx.schema)
    started = time.perf_counter()
    if ctx.task is TaskType.CLASSIFICATION:
        proba = ctx.pipeline.predict_proba(frame)
        indexes = proba.argmax(axis=1)
        confidence = proba[:, 1] if proba.shape[1] == 2 else proba.max(axis=1)
        raw = indexes.astype(float)
    else:
        raw = np.asarray(ctx.pipeline.predict(frame), dtype=float)
        indexes = None
        confidence = None
    per_row_ms = (time.perf_counter() - started) * 1000.0 / len(records)

    outputs: list[PredictionOutput] = []
    for position, record in enumerate(records):
        request_id = uuid.uuid4().hex
        probability = None if confidence is None else float(confidence[position])
        if indexes is not None:
            prediction: str | float = ctx.inverse_labels[int(indexes[position])]
        else:
            prediction = float(raw[position])
        db.add(
            PredictionLog(
                request_id=request_id,
                model_version=ctx.model_version.id,
                input_json=_record_to_json(record),
                prediction=float(raw[position]),
                probability=probability,
                latency_ms=per_row_ms,
            )
        )
        outputs.append(
            PredictionOutput(
                request_id=request_id,
                model_version_id=ctx.model_version.id,
                algo=ctx.model_version.algo,
                prediction=prediction,
                probability=probability,
                latency_ms=per_row_ms,
                warnings=tuple(warnings[position]),
            )
        )
    db.flush()
    return outputs


def predict_one(db: Session, dataset_id: int, features: Mapping[str, Any]) -> PredictionOutput:
    """Score one record with the dataset's champion and commit the log row."""
    champion = get_current_champion(db, dataset_id)
    ctx = load_context(db, champion.id)
    output = score_records(db, ctx, [dict(features)])[0]
    db.commit()
    return output


def attach_feedback(db: Session, request_id: str, ground_truth: Any) -> PredictionLog:
    """Store the real outcome of a past prediction (needed for performance drift).

    Raises:
        ModelNotFoundError: unknown request id.
        ServingError: the label is not a class the model knows.
    """
    log = db.scalar(select(PredictionLog).where(PredictionLog.request_id == request_id))
    if log is None:
        raise ModelNotFoundError(f"Unknown request_id '{request_id}'.")
    mv = db.get(ModelVersion, log.model_version)
    mapping = mv.lineage_json.get("label_mapping") if mv else None
    if mapping is not None:
        key = str(ground_truth)
        if key not in mapping:
            raise ServingError(f"Label '{ground_truth}' is not a known class: {sorted(mapping)}.")
        value = float(mapping[key])
    else:
        try:
            value = float(ground_truth)
        except (TypeError, ValueError) as exc:
            raise ServingError("Ground truth for a regression model must be a number.") from exc
    log.ground_truth = value
    db.commit()
    return log
