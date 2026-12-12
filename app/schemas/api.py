"""Pydantic request and response models for the Recalibra HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DatasetOut(BaseModel):
    """A stored dataset with its upload-time profile."""

    id: int
    name: str
    rows: int
    cols: int
    task_type: str
    target: str
    sha256: str
    created_at: datetime
    profile: dict[str, Any] = Field(default_factory=dict)


class DatasetPreview(BaseModel):
    """First rows of the normalized dataset."""

    columns: list[str]
    rows: list[dict[str, Any]]


class QueuedOut(BaseModel):
    """Acknowledgement for a background job."""

    status: str
    dataset_id: int
    message: str


class ExperimentCreate(BaseModel):
    """Training request. Unset fields fall back to configs/config.yaml."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: int = Field(gt=0)
    models: list[str] | None = None
    cv_folds: int | None = Field(default=None, ge=2, le=20)
    tuning_enabled: bool | None = None
    trials: int | None = Field(default=None, ge=1, le=300)
    timeout_sec: int | None = Field(default=None, ge=10, le=3600)


class ExperimentOut(BaseModel):
    """One training run."""

    id: int
    dataset_id: int
    status: str
    progress: float
    error_message: str | None
    config_json: dict[str, Any]
    started_at: datetime
    finished_at: datetime | None


class LeaderboardRow(BaseModel):
    """One model version in the Champion vs Challenger leaderboard."""

    version_id: int
    experiment_id: int
    algo: str
    tag: str | None
    metric_name: str
    cv_mean: float | None
    cv_std: float | None
    test_score: float | None
    latency_ms: float | None
    size_kb: float | None
    train_time_sec: float | None
    created_at: datetime
    promoted_at: datetime | None
    mlflow_run_id: str


class FeatureImportance(BaseModel):
    """Share of model importance for one raw feature."""

    feature: str
    importance: float


class ModelDetail(BaseModel):
    """Everything shown on the Model Detail screen."""

    version: LeaderboardRow
    params: dict[str, Any]
    lineage: dict[str, Any]
    metrics: dict[str, Any]
    latency_p95_ms: float | None
    feature_importance: list[FeatureImportance]


class DriftReportOut(BaseModel):
    """One stored drift check."""

    id: int
    model_version_id: int
    created_at: datetime
    window_start: datetime
    window_end: datetime
    n_rows: int
    n_labeled: int
    health_score: float
    status: str
    data_penalty: float
    pred_penalty: float
    perf_penalty: float
    pred_psi: float | None
    perf_metric: float | None
    perf_drop: float | None
    psi: dict[str, float | None]
    ks: dict[str, Any]
    details: dict[str, Any]


class MonitorSummary(BaseModel):
    """Top metric strip of the monitoring screens."""

    dataset_id: int
    datasets_total: int
    experiments_total: int
    champion_version_id: int | None
    champion_algo: str | None
    health_score: float | None
    status: str | None
    max_psi: float | None
    latency_p95_ms: float | None
    predictions_total: int
    labeled_total: int
    open_alerts: int


class AlertOut(BaseModel):
    """A deduplicated alert."""

    id: int
    model_version_id: int
    severity: str
    title: str
    detail: dict[str, Any]
    created_at: datetime
    resolved_at: datetime | None


class RetrainRequest(BaseModel):
    """Start a challenger retrain from the dataset's current champion."""

    dataset_id: int = Field(gt=0)
    reason: str = Field(default="manual", max_length=200)


class RetrainJobOut(BaseModel):
    """Retrain history row with the champion vs challenger report."""

    id: int
    status: str
    decision: str | None
    reason: str
    champion_version: int | None
    challenger_version: int | None
    error_message: str | None
    report: dict[str, Any] | None
    created_at: datetime
    finished_at: datetime | None


class PromoteRequest(BaseModel):
    """Human approval. confirm must be true."""

    confirm: bool = False


class RollbackOut(BaseModel):
    """Result of a rollback."""

    dataset_id: int
    restored_version_id: int


class RecentPrediction(BaseModel):
    """A recent prediction, used to pick one for explanation."""

    request_id: str
    created_at: datetime
    model_version_id: int
    prediction: float
    probability: float | None
    ground_truth: float | None


class ExplainResponse(BaseModel):
    """SHAP explanation for one logged prediction."""

    request_id: str
    algo: str
    method: str
    prediction: str | float
    probability: float | None
    base_value: float
    output_value: float
    class_index: int | None
    contributions: list[dict[str, Any]]
    summary: list[str]
    warnings: list[str]


class EventOut(BaseModel):
    """One row of the live activity rail."""

    kind: str
    at: datetime
    title: str
    severity: str
    detail: dict[str, Any] = Field(default_factory=dict)


class TrafficRequest(BaseModel):
    """Simulate normal or drifted traffic with optional ground-truth feedback."""

    dataset_id: int = Field(gt=0)
    n: int = Field(default=200, ge=1, le=2000)
    drifted: bool = False
    drift_factor: float = Field(default=2.5, ge=1.0, le=10.0)
    feedback_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    concept_shift: bool = False
    seed: int | None = None


class TrafficOut(BaseModel):
    """What the simulator sent."""

    dataset_id: int
    champion_version_id: int
    sent: int
    drifted: bool
    feedback_stored: int
    sample_request_ids: list[str]


class SystemStatus(BaseModel):
    """Health of the API's dependencies."""

    api: str
    database: str
    mlflow_tracking_uri: str
    scheduler: dict[str, Any]
