"""Traffic simulator: send normal or drifted records through the real serving path.

Drifted traffic scales the first numeric features and swaps some categories for unseen
values, so PSI, unseen-share alerts and performance drift all react as in production.
Ground truth for a fraction of requests is stored as feedback.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import PredictionLog
from app.services.ingestion import load_dataset_frame
from app.services.queries import champion_for
from app.services.serving import ModelNotFoundError, load_context, score_records
from app.utils.logger import get_logger

logger = get_logger(__name__)

DRIFTED_NUMERIC_FEATURES = 5
UNSEEN_CATEGORY_RATE = 0.3
UNSEEN_CATEGORY_NAME = "unseen_category"


def _py(value: Any) -> Any:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def simulate_traffic(
    db: Session,
    dataset_id: int,
    *,
    n: int,
    drifted: bool,
    drift_factor: float,
    feedback_rate: float,
    concept_shift: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """Score ``n`` sampled rows with the champion and store feedback for a share of them.

    concept_shift (classification only): when traffic is drifted, the TRUE label of rows
    above the training median of the second numeric feature flips. This is real concept
    drift: the champion becomes wrong, and a challenger retrained on the feedback can learn
    the new rule. Without it, the drift is covariate-only and AUC often stays unchanged.
    """
    from app.db.models import Dataset

    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise ModelNotFoundError(f"Dataset {dataset_id} not found.")
    champion = champion_for(db, dataset)
    if champion is None:
        raise ModelNotFoundError("No champion yet. Train this dataset first.")
    ctx = load_context(db, champion.id)
    frame = load_dataset_frame(dataset)
    rng = np.random.default_rng(seed)
    sample = frame.sample(n=n, replace=n > len(frame), random_state=seed).reset_index(drop=True)

    drifted_numeric = ctx.schema.numeric[:DRIFTED_NUMERIC_FEATURES]
    flip_column = ctx.schema.numeric[1] if len(ctx.schema.numeric) > 1 else ctx.schema.numeric[0]
    flip_threshold = float(frame[flip_column].median())
    flips: list[bool] = []
    records: list[dict[str, Any]] = []
    for _, row in sample.iterrows():
        record = {column: _py(row[column]) for column in ctx.schema.columns}
        flips.append(
            bool(drifted and concept_shift and (_py(row[flip_column]) or 0.0) > flip_threshold)
        )
        if drifted:
            for column in drifted_numeric:
                if record[column] is not None:
                    record[column] = float(record[column]) * drift_factor
            for column in ctx.schema.categorical:
                if record[column] is not None and rng.random() < UNSEEN_CATEGORY_RATE:
                    record[column] = UNSEEN_CATEGORY_NAME
        records.append(record)

    outputs = score_records(db, ctx, records)
    request_ids = [o.request_id for o in outputs]
    labels = sample[dataset.target].tolist()
    if concept_shift and ctx.task.value == "classification":
        labels = [
            (1 - int(label)) if flip and str(label) in {"0", "1"} else label
            for label, flip in zip(labels, flips, strict=True)
        ]
    mapping = ctx.label_mapping

    logs = {
        log.request_id: log
        for log in db.scalars(
            select(PredictionLog).where(PredictionLog.request_id.in_(request_ids))
        ).all()
    }
    feedback_stored = 0
    for request_id, label in zip(request_ids, labels, strict=True):
        if rng.random() >= feedback_rate:
            continue
        value = float(mapping[str(label)]) if mapping is not None else float(label)
        logs[request_id].ground_truth = value
        feedback_stored += 1
    db.commit()
    logger.info(
        "Traffic simulated",
        extra={
            "dataset_id": dataset_id,
            "sent": len(records),
            "drifted": drifted,
            "feedback": feedback_stored,
        },
    )
    return {
        "dataset_id": dataset_id,
        "champion_version_id": champion.id,
        "sent": len(records),
        "drifted": drifted,
        "feedback_stored": feedback_stored,
        "sample_request_ids": request_ids[:5],
    }


def frame_to_records(frame: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    """Helper used by previews: NaN -> None, numpy scalars -> Python values."""
    head = frame.head(limit)
    clean = head.astype(object).where(head.notna(), None)
    return [{str(k): _py(v) for k, v in row.items()} for row in clean.to_dict(orient="records")]
