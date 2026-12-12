"""M10 - SHAP explanations: which features pushed one prediction up or down.

Tree models use shap.TreeExplainer. Linear models use shap.LinearExplainer with a
background sample from the training split. Transformed one-hot / scaled columns are summed
back to their RAW feature, so the explanation speaks the user's language.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_app_config
from app.db.enums import TaskType
from app.db.models import PredictionLog
from app.services.features import build_feature_frame, raw_feature_of
from app.services.preprocessing import FeatureSchema
from app.services.reference import load_reference_train
from app.services.serving import load_context
from app.utils.logger import get_logger

logger = get_logger(__name__)

TREE_ALGOS = frozenset({"random_forest", "xgboost", "lightgbm"})
LINEAR_ALGOS = frozenset({"logistic", "ridge"})
BACKGROUND_ROWS = 100


class ExplainError(RuntimeError):
    """Explanation is not available for this model or request."""


def _sentence(item: dict[str, Any], is_classification: bool) -> str:
    direction = "raised" if item["contribution"] > 0 else "lowered"
    unit = "the log-odds of the positive class" if is_classification else "the predicted value"
    return (
        f"{item['label']} = {item['value']} {direction} {unit} by {abs(item['contribution']):.3f}."
    )


def _display_value(value: Any) -> Any:
    """JSON-friendly display value for a raw feature."""
    if value is None or isinstance(value, (str, int, float)):
        return value
    return str(value)


def explain_record(
    *,
    algo: str,
    task: TaskType,
    pipeline: Pipeline,
    schema: FeatureSchema,
    record: Mapping[str, Any],
    background: pd.DataFrame,
    top_k: int = 8,
    feature_labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """SHAP contributions per raw feature for one record.

    ``output_value`` equals ``base_value`` plus the sum of ALL feature contributions, which
    is the additivity property of SHAP. The model output is log-odds for classification.
    """
    frame, warnings = build_feature_frame([record], schema)
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    x = prep.transform(frame)
    names = [str(n) for n in prep.get_feature_names_out()]

    if algo in TREE_ALGOS:
        method = "tree"
        explanation = shap.TreeExplainer(model)(x)
    elif algo in LINEAR_ALGOS:
        method = "linear"
        bg = prep.transform(background.head(BACKGROUND_ROWS))
        explanation = shap.LinearExplainer(model, bg)(x)
    else:
        raise ExplainError(f"No explainer for algorithm '{algo}'.")

    values = np.asarray(explanation.values, dtype=float)
    base = np.asarray(explanation.base_values, dtype=float)
    is_classification = task is TaskType.CLASSIFICATION
    class_index = 0
    probability: float | None = None
    if is_classification:
        proba = pipeline.predict_proba(frame)[0]
        class_index = 1 if len(proba) == 2 else int(np.argmax(proba))
        probability = float(proba[class_index])
        if values.ndim == 3:
            values = values[:, :, class_index]
        if base.ndim == 2:
            base = base[:, class_index]
    row = values[0]
    base_value = float(np.ravel(base)[0])

    raw_columns = list(schema.columns)
    totals: dict[str, float] = defaultdict(float)
    for name, value in zip(names, row, strict=True):
        totals[raw_feature_of(name, raw_columns)] += float(value)
    labels = feature_labels or {}
    ranked = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)[:top_k]
    contributions = []
    for feature, value in ranked:
        raw_value = record.get(feature)
        contributions.append(
            {
                "feature": feature,
                "label": labels.get(feature, feature),
                "value": raw_value
                if raw_value is None or isinstance(raw_value, (str, int, float))
                else str(raw_value),
                "contribution": round(value, 6),
            }
        )
    return {
        "method": method,
        "algo": algo,
        "base_value": base_value,
        "output_value": base_value + float(row.sum()),
        "class_index": class_index if is_classification else None,
        "probability": probability,
        "contributions": contributions,
        "summary": [_sentence(item, is_classification) for item in contributions],
        "warnings": warnings[0],
    }


def explain_request(db: Session, request_id: str, top_k: int = 8) -> dict[str, Any]:
    """Explain a logged prediction using its stored input and the model that made it."""
    log = db.scalar(select(PredictionLog).where(PredictionLog.request_id == request_id))
    if log is None:
        raise ExplainError(f"Unknown request_id '{request_id}'.")
    ctx = load_context(db, log.model_version)
    reference = load_reference_train(ctx.dataset, ctx.schema, ctx.task)
    result = explain_record(
        algo=ctx.model_version.algo,
        task=ctx.task,
        pipeline=ctx.pipeline,
        schema=ctx.schema,
        record=log.input_json,
        background=reference.X,
        top_k=top_k,
        feature_labels=get_app_config().feature_labels,
    )
    if ctx.task is TaskType.CLASSIFICATION:
        result["prediction"] = ctx.inverse_labels[int(log.prediction)]
    else:
        result["prediction"] = log.prediction
    result["request_id"] = request_id
    return result
