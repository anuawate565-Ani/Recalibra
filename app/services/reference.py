"""Training-split reference data for drift tests and SHAP background samples.

The split is recomputed with the same config and seed used at training time, so the
reference rows are exactly the training rows (never validation or test rows).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_app_config
from app.db.enums import TaskType
from app.db.models import Baseline, Dataset
from app.services.ingestion import load_dataset_frame
from app.services.preprocessing import FeatureSchema, encode_target, prepare_split


@dataclass
class ReferenceTrain:
    """Train split features, targets and label mapping."""

    X: pd.DataFrame
    y: np.ndarray
    label_mapping: dict[str, int] | None


def load_reference_train(dataset: Dataset, schema: FeatureSchema, task: TaskType) -> ReferenceTrain:
    """Recreate the training split of a dataset for a given feature schema."""
    cfg = get_app_config()
    frame = load_dataset_frame(dataset)
    y, mapping = encode_target(frame[dataset.target], task)
    split = prepare_split(frame, schema, y, task, cfg.split, cfg.random_state)
    return ReferenceTrain(X=split.X_train, y=split.y_train, label_mapping=mapping)


def latest_baseline_payload(db: Session, dataset_id: int) -> dict | None:
    """``stats_json`` of the newest baseline for a dataset, or None."""
    row = db.scalar(
        select(Baseline)
        .where(Baseline.dataset_id == dataset_id)
        .order_by(Baseline.id.desc())
        .limit(1)
    )
    return None if row is None else row.stats_json
