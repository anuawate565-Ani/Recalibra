"""SQLAlchemy 2.x ORM models - the 9 tables of blueprint Section 8.

Conventions
-----------
* Every table keeps the columns listed in the blueprint. A few *additive* columns were
  added where a later module needs them (they are marked ``# +`` in the code).
* ``model_version`` columns on ``predictions_log``, ``drift_reports`` and ``alerts``
  hold the **primary key of ``model_versions``** (``model_versions.id``), enforced by a
  foreign key. ``model_versions.version`` is the MLflow registry version number.
* Classification labels are stored label-encoded as floats (``prediction``,
  ``ground_truth``); the mapping back to original labels lives in
  ``model_versions.lineage_json["label_mapping"]`` (written in Phase 2).
* All timestamps are timezone-aware UTC.
* Enum-like columns are strings guarded by CHECK constraints (see ``app/db/enums.py``).
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.db.enums import (
    AlertSeverity,
    ExperimentStatus,
    HealthStatus,
    ModelTag,
    RetrainDecision,
    RetrainStatus,
    TaskType,
)

# Deterministic constraint names make future migrations (Alembic) painless.
NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


def utcnow() -> datetime:
    """Current time as a timezone-aware UTC datetime."""
    return datetime.now(UTC)


def _in_list(enum_cls: type[StrEnum]) -> str:
    """Render ``'a', 'b', 'c'`` for use inside a CHECK constraint."""
    return ", ".join(f"'{member.value}'" for member in enum_cls)


class Base(DeclarativeBase):
    """Declarative base with a deterministic naming convention."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def _created_at() -> Mapped[datetime]:
    return mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, server_default=func.now()
    )


# --------------------------------------------------------------------------- #
# 1. datasets
# --------------------------------------------------------------------------- #
class Dataset(Base):
    """An uploaded dataset (the parquet copy lives at ``file_path``)."""

    __tablename__ = "datasets"
    __table_args__ = (CheckConstraint(f"task_type IN ({_in_list(TaskType)})", name="task_type"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    rows: Mapped[int] = mapped_column(Integer, nullable=False)
    cols: Mapped[int] = mapped_column(Integer, nullable=False)
    task_type: Mapped[str] = mapped_column(String(20), nullable=False)
    target: Mapped[str] = mapped_column(String(255), nullable=False)
    profile_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # + DatasetProfile
    created_at: Mapped[datetime] = _created_at()

    baselines: Mapped[list[Baseline]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", passive_deletes=True
    )
    experiments: Mapped[list[Experiment]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", passive_deletes=True
    )


# --------------------------------------------------------------------------- #
# 2. baselines
# --------------------------------------------------------------------------- #
class Baseline(Base):
    """Statistical fingerprint of the TRAIN split - the reference for drift checks."""

    __tablename__ = "baselines"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    stats_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = _created_at()

    dataset: Mapped[Dataset] = relationship(back_populates="baselines")


# --------------------------------------------------------------------------- #
# 3. experiments
# --------------------------------------------------------------------------- #
class Experiment(Base):
    """One training run: a group of candidate models trained on one dataset."""

    __tablename__ = "experiments"
    __table_args__ = (CheckConstraint(f"status IN ({_in_list(ExperimentStatus)})", name="status"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=ExperimentStatus.QUEUED.value
    )
    config_json: Mapped[dict[str, Any]] = mapped_column(  # + models, cv folds, tuning on/off
        JSONB, nullable=False, default=dict
    )
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)  # + 0.0 .. 1.0
    error_message: Mapped[str | None] = mapped_column(Text)  # +
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    dataset: Mapped[Dataset] = relationship(back_populates="experiments")
    model_versions: Mapped[list[ModelVersion]] = relationship(
        back_populates="experiment", cascade="all, delete-orphan", passive_deletes=True
    )


# --------------------------------------------------------------------------- #
# 4. model_versions
# --------------------------------------------------------------------------- #
class ModelVersion(Base):
    """Every trained model version (leaderboard row + registry tag)."""

    __tablename__ = "model_versions"
    __table_args__ = (
        CheckConstraint(f"tag IN ({_in_list(ModelTag)})", name="tag"),
        UniqueConstraint(
            "registered_name", "version", name="uq_model_versions_registered_name_version"
        ),
        # Business rule "only one champion at a time", enforced by the database itself.
        # NOTE for promotion code: archive the old champion (and flush) BEFORE tagging the new one.
        Index(
            "uq_model_versions_one_champion_per_name",
            "registered_name",
            unique=True,
            postgresql_where=text("tag = 'champion'"),
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    experiment_id: Mapped[int] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    registered_name: Mapped[str] = mapped_column(String(255), nullable=False)  # + MLflow name
    algo: Mapped[str] = mapped_column(String(50), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)  # MLflow registry version
    mlflow_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    metric_name: Mapped[str] = mapped_column(String(30), nullable=False)  # + roc_auc | rmse
    cv_mean: Mapped[float | None] = mapped_column(Float)
    cv_std: Mapped[float | None] = mapped_column(Float)  # +
    test_score: Mapped[float | None] = mapped_column(Float)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    size_kb: Mapped[float | None] = mapped_column(Float)
    train_time_sec: Mapped[float | None] = mapped_column(Float)  # +
    params_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(  # + e.g. validation metric baseline
        JSONB, nullable=False, default=dict
    )
    lineage_json: Mapped[dict[str, Any]] = mapped_column(  # + dataset hash, features, git commit
        JSONB, nullable=False, default=dict
    )
    tag: Mapped[str | None] = mapped_column(String(20))
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # + rollback
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # + rollback
    created_at: Mapped[datetime] = _created_at()

    experiment: Mapped[Experiment] = relationship(back_populates="model_versions")


# --------------------------------------------------------------------------- #
# 5. predictions_log
# --------------------------------------------------------------------------- #
class PredictionLog(Base):
    """Every served prediction - the raw material for drift monitoring."""

    __tablename__ = "predictions_log"
    __table_args__ = (
        Index("ix_predictions_log_model_version_created_at", "model_version", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    model_version: Mapped[int] = mapped_column(  # = model_versions.id
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False
    )
    input_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    prediction: Mapped[float] = mapped_column(Float, nullable=False)
    probability: Mapped[float | None] = mapped_column(Float)  # classification only
    ground_truth: Mapped[float | None] = mapped_column(Float)  # filled later by /feedback
    latency_ms: Mapped[float | None] = mapped_column(Float)  # +
    created_at: Mapped[datetime] = _created_at()


# --------------------------------------------------------------------------- #
# 6. drift_reports
# --------------------------------------------------------------------------- #
class DriftReport(Base):
    """Result of one drift check, including the health score."""

    __tablename__ = "drift_reports"
    __table_args__ = (
        CheckConstraint(f"status IN ({_in_list(HealthStatus)})", name="status"),
        Index("ix_drift_reports_model_version_created_at", "model_version", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version: Mapped[int] = mapped_column(  # = model_versions.id
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False
    )
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    n_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)  # +
    n_labeled: Mapped[int] = mapped_column(Integer, nullable=False, default=0)  # +
    psi_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    ks_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    details_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # + chi2, unseen share
    pred_psi: Mapped[float | None] = mapped_column(Float)
    perf_metric: Mapped[float | None] = mapped_column(Float)
    perf_drop: Mapped[float | None] = mapped_column(Float)
    data_penalty: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    pred_penalty: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    perf_penalty: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    health_score: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    created_at: Mapped[datetime] = _created_at()


# --------------------------------------------------------------------------- #
# 7. alerts
# --------------------------------------------------------------------------- #
class Alert(Base):
    """An alert raised by the health/drift rules. Open while ``resolved_at`` is NULL."""

    __tablename__ = "alerts"
    __table_args__ = (
        CheckConstraint(f"severity IN ({_in_list(AlertSeverity)})", name="severity"),
        Index("ix_alerts_dedupe_key_created_at", "dedupe_key", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version: Mapped[int] = mapped_column(  # = model_versions.id
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    severity: Mapped[str] = mapped_column(String(20), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    detail_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    dedupe_key: Mapped[str] = mapped_column(String(255), nullable=False)  # + 24h de-duplication
    created_at: Mapped[datetime] = _created_at()
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# --------------------------------------------------------------------------- #
# 8. retrain_jobs
# --------------------------------------------------------------------------- #
class RetrainJob(Base):
    """History of retrain runs and the champion vs challenger decision."""

    __tablename__ = "retrain_jobs"
    __table_args__ = (
        CheckConstraint(f"status IN ({_in_list(RetrainStatus)})", name="status"),
        CheckConstraint(f"decision IN ({_in_list(RetrainDecision)})", name="decision"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    reason: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=RetrainStatus.QUEUED.value
    )
    challenger_version: Mapped[int | None] = mapped_column(  # = model_versions.id
        ForeignKey("model_versions.id", ondelete="SET NULL")
    )
    champion_version: Mapped[int | None] = mapped_column(  # = model_versions.id
        ForeignKey("model_versions.id", ondelete="SET NULL")
    )
    decision: Mapped[str | None] = mapped_column(String(30))
    report_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # + comparison table
    error_message: Mapped[str | None] = mapped_column(Text)  # +
    created_at: Mapped[datetime] = _created_at()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# --------------------------------------------------------------------------- #
# 9. config_audit
# --------------------------------------------------------------------------- #
class ConfigAudit(Base):
    """Audit trail of threshold / weight changes (nice-to-have in the blueprint)."""

    __tablename__ = "config_audit"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    old_value: Mapped[str | None] = mapped_column(Text)
    new_value: Mapped[str | None] = mapped_column(Text)
    changed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, server_default=func.now()
    )
