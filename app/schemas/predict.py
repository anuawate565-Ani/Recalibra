"""Request and response schemas for the prediction API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Score one record with the champion model of a dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: int = Field(gt=0)
    features: dict[str, Any] = Field(min_length=1)


class PredictResponse(BaseModel):
    """Prediction plus the id that links it to logs, feedback and explanations."""

    request_id: str
    dataset_id: int
    model_version_id: int
    algo: str
    prediction: str | float
    probability: float | None
    latency_ms: float
    warnings: list[str]


class FeedbackRequest(BaseModel):
    """Attach the real outcome to a past prediction (needed for performance drift)."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=8, max_length=64)
    ground_truth: str | float
