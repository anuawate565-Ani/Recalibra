"""String enums shared by the database models and the services.

Stored as plain strings in PostgreSQL (guarded by CHECK constraints) rather than native
enum types, so adding a value later is a one-line change instead of an ``ALTER TYPE``.
"""

from __future__ import annotations

from enum import StrEnum


class TaskType(StrEnum):
    """Kind of supervised problem."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class ExperimentStatus(StrEnum):
    """Lifecycle of a training experiment."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class ModelTag(StrEnum):
    """Registry tag of a model version (only one champion per registered model)."""

    CHAMPION = "champion"
    CHALLENGER = "challenger"
    ARCHIVED = "archived"


class HealthStatus(StrEnum):
    """Color-coded model health: green / yellow / red."""

    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertSeverity(StrEnum):
    """Severity of an alert."""

    WARNING = "warning"
    CRITICAL = "critical"


class RetrainStatus(StrEnum):
    """Lifecycle of a retrain job."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class RetrainDecision(StrEnum):
    """Outcome of the champion vs challenger comparison."""

    PENDING_CONFIRMATION = "pending_confirmation"
    PROMOTED = "promoted"
    REJECTED = "rejected"
