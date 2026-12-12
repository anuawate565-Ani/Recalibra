"""Application configuration.

Two layers, kept deliberately separate:

* :class:`Settings`  - environment / secrets (``.env``): database URL, ports, paths.
* :class:`AppConfig` - tunable ML/drift/health/retrain parameters (``configs/config.yaml``).

Both are validated with Pydantic v2, so a typo or a bad value fails fast at startup
with a readable message instead of surfacing as a confusing bug later.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
ENV_FILE: Path = PROJECT_ROOT / ".env"

REQUIRED_DRIVER = "postgresql+psycopg"
DEFAULT_MLFLOW_TRACKING_URI = "sqlite:////tmp/mlflow.db"


class ConfigurationError(RuntimeError):
    """Raised when the environment or YAML configuration is missing or invalid."""


# --------------------------------------------------------------------------- #
# Environment settings (.env)
# --------------------------------------------------------------------------- #
class Settings(BaseSettings):
    """Environment-driven settings. Values come from ``.env`` or real env vars."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Recalibra"
    app_env: Literal["development", "testing", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["console", "json"] = "console"

    # Database (PostgreSQL only - no SQLite fallback by design)
    database_url: SecretStr
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=5, ge=0, le=50)
    db_pool_recycle_seconds: int = Field(default=1800, ge=30)
    db_echo: bool = False

    # MLflow (uses MLFLOW_TRACKING_URI, falls back to DATABASE_URL, then /tmp SQLite)
    mlflow_tracking_uri: str = Field(default="", repr=False)

    # API / UI
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_base_url: str = "http://127.0.0.1:8000"
    ui_port: int = Field(default=8501, ge=1, le=65535)

    # Files
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    config_path: Path = PROJECT_ROOT / "configs" / "config.yaml"
    max_upload_mb: int = Field(default=50, ge=1, le=2048)

    # Security and deployment
    # Empty or unset = no key needed (local development). Set it for any public deployment.
    recalibra_api_key: SecretStr | None = None
    # Comma-separated browser origins allowed by CORS, e.g. "https://my-ui.example.com".
    cors_origins: str = "http://127.0.0.1:8501,http://localhost:8501"

    # Optional (v2)
    groq_api_key: SecretStr | None = None

    # ----------------------------- validators ----------------------------- #
    @field_validator("database_url")
    @classmethod
    def _validate_database_url(cls, value: SecretStr) -> SecretStr:
        """Accept only ``postgresql+psycopg://`` URLs and explain how to fix others."""
        raw = value.get_secret_value().strip()
        if not raw:
            raise ValueError("DATABASE_URL is empty. Copy .env.example to .env and fill it in.")
        try:
            url = make_url(raw)
        except ArgumentError as exc:
            raise ValueError(
                "DATABASE_URL could not be parsed. Special characters in the password "
                "must be URL-encoded (@ -> %40, # -> %23, / -> %2F)."
            ) from exc
        if url.drivername != REQUIRED_DRIVER:
            raise ValueError(
                f"DATABASE_URL must start with '{REQUIRED_DRIVER}://' "
                f"(got '{url.drivername}://'). Recalibra uses PostgreSQL only; "
                "if Supabase gave you 'postgresql://', add '+psycopg'."
            )
        if not url.host:
            raise ValueError("DATABASE_URL has no host.")
        return SecretStr(raw)

    @field_validator("mlflow_tracking_uri", mode="before")
    @classmethod
    def _normalize_mlflow_tracking_uri(cls, value: object) -> str:
        """Normalize None/whitespace so empty values trigger fallback resolution."""
        if value is None:
            return ""
        return str(value).strip()

    @model_validator(mode="after")
    def _resolve_mlflow_tracking_uri(self) -> Settings:
        """Fall back to DATABASE_URL when MLFLOW_TRACKING_URI is unset, else /tmp SQLite."""
        if not self.mlflow_tracking_uri:
            db_uri = self.database_url.get_secret_value().strip() if self.database_url else ""
            self.mlflow_tracking_uri = db_uri or DEFAULT_MLFLOW_TRACKING_URI
        return self

    @field_validator("artifacts_dir", "config_path")
    @classmethod
    def _resolve_relative_paths(cls, value: Path) -> Path:
        """Relative paths in ``.env`` are interpreted relative to the project root."""
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    # ------------------------------ helpers ------------------------------- #
    @property
    def safe_database_url(self) -> str:
        """Database URL with the password masked - safe to log."""
        return make_url(self.database_url.get_secret_value()).render_as_string(hide_password=True)

    def api_key_value(self) -> str:
        """The configured API key, or an empty string when authentication is disabled."""
        if self.recalibra_api_key is None:
            return ""
        return self.recalibra_api_key.get_secret_value().strip()

    @property
    def cors_origin_list(self) -> list[str]:
        """CORS origins as a clean list (empty entries removed)."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        """Maximum accepted upload size in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @property
    def datasets_dir(self) -> Path:
        """Folder for uploaded datasets stored as parquet."""
        return self.artifacts_dir / "datasets"

    @property
    def baselines_dir(self) -> Path:
        """Folder for baseline fingerprints (JSON)."""
        return self.artifacts_dir / "baselines"

    @property
    def plots_dir(self) -> Path:
        """Folder for evaluation plots (ROC, PR, confusion matrix, ...)."""
        return self.artifacts_dir / "plots"

    @property
    def shap_dir(self) -> Path:
        """Folder for SHAP artifacts."""
        return self.artifacts_dir / "shap"

    @property
    def models_dir(self) -> Path:
        """Folder for serialized model pipelines."""
        return self.artifacts_dir / "models"

    def ensure_directories(self) -> None:
        """Create all artifact folders if they do not exist yet."""
        for folder in (
            self.artifacts_dir,
            self.datasets_dir,
            self.baselines_dir,
            self.plots_dir,
            self.shap_dir,
            self.models_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# YAML configuration (configs/config.yaml)
# --------------------------------------------------------------------------- #
class _StrictModel(BaseModel):
    """Base for YAML sections: immutable, and unknown keys are rejected (typo safety)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


ClassificationAlgo = Literal["logistic", "random_forest", "xgboost", "lightgbm"]
RegressionAlgo = Literal["ridge", "random_forest", "xgboost", "lightgbm"]


class SplitConfig(_StrictModel):
    """Train / validation / test split fractions."""

    test_size: float = Field(default=0.15, gt=0.0, lt=0.5)
    val_size: float = Field(default=0.15, gt=0.0, lt=0.5)
    stratify: bool = True

    @model_validator(mode="after")
    def _check_total(self) -> SplitConfig:
        if self.test_size + self.val_size >= 0.6:
            raise ValueError("test_size + val_size must be < 0.6 so train keeps most data.")
        return self


class ModelsConfig(_StrictModel):
    """Algorithms trained per task type."""

    classification: list[ClassificationAlgo] = Field(min_length=1)
    regression: list[RegressionAlgo] = Field(min_length=1)


class TuningConfig(_StrictModel):
    """Optuna hyper-parameter tuning settings."""

    enabled: bool = True
    trials_initial: int = Field(default=30, ge=1)
    trials_retrain: int = Field(default=15, ge=1)
    timeout_sec: int = Field(default=300, ge=1)


class DriftConfig(_StrictModel):
    """Drift detection thresholds (blueprint Section 10)."""

    window_size: int = Field(default=500, ge=10)
    psi_warning: float = Field(default=0.10, gt=0.0)
    psi_critical: float = Field(default=0.25, gt=0.0)
    ks_alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    perf_warning: float = Field(default=0.05, gt=0.0)
    perf_critical: float = Field(default=0.10, gt=0.0)
    unseen_category_warning: float = Field(default=0.05, gt=0.0, lt=1.0)
    top_n_features: int = Field(default=10, ge=1)

    @model_validator(mode="after")
    def _check_ordering(self) -> DriftConfig:
        if self.psi_warning >= self.psi_critical:
            raise ValueError("psi_warning must be smaller than psi_critical.")
        if self.perf_warning >= self.perf_critical:
            raise ValueError("perf_warning must be smaller than perf_critical.")
        return self


class HealthWeights(_StrictModel):
    """Weights of the three penalties in the health score."""

    data: float = Field(default=0.4, ge=0.0, le=1.0)
    prediction: float = Field(default=0.2, ge=0.0, le=1.0)
    performance: float = Field(default=0.4, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_sum(self) -> HealthWeights:
        total = self.data + self.prediction + self.performance
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"health weights must sum to 1.0 (got {total:.4f}).")
        return self


class HealthConfig(_StrictModel):
    """Health score weights and status thresholds."""

    weights: HealthWeights = HealthWeights()
    critical_below: float = Field(default=60.0, ge=0.0, le=100.0)
    warning_below: float = Field(default=80.0, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _check_ordering(self) -> HealthConfig:
        if self.critical_below >= self.warning_below:
            raise ValueError("critical_below must be smaller than warning_below.")
        return self


class AlertsConfig(_StrictModel):
    """Alert de-duplication settings."""

    dedupe_window_hours: int = Field(default=24, ge=1)


class RetrainConfig(_StrictModel):
    """Champion / challenger promotion gates."""

    min_improvement: float = Field(default=0.005, ge=0.0)
    max_p95_latency_ms: float = Field(default=100.0, gt=0.0)
    max_model_size_mb: float = Field(default=50.0, gt=0.0)
    holdout_fraction: float = Field(default=0.2, gt=0.0, lt=0.5)


class SchedulerConfig(_StrictModel):
    """APScheduler job schedule."""

    drift_check_minutes: int = Field(default=10, ge=1)
    retrain_check_cron: str = "0 2 * * 1"

    @field_validator("retrain_check_cron")
    @classmethod
    def _check_cron(cls, value: str) -> str:
        if len(value.split()) != 5:
            raise ValueError("retrain_check_cron must have 5 space-separated fields.")
        return value


class LLMConfig(_StrictModel):
    """Optional LLM polishing of explanations (v2)."""

    enabled: bool = False
    provider: Literal["groq"] = "groq"


class AppConfig(_StrictModel):
    """Root of ``configs/config.yaml``."""

    random_state: int = 42
    split: SplitConfig = SplitConfig()
    cv_folds: int = Field(default=5, ge=2, le=20)
    models: ModelsConfig
    tuning: TuningConfig = TuningConfig()
    drift: DriftConfig = DriftConfig()
    health: HealthConfig = HealthConfig()
    alerts: AlertsConfig = AlertsConfig()
    retrain: RetrainConfig = RetrainConfig()
    scheduler: SchedulerConfig = SchedulerConfig()
    llm: LLMConfig = LLMConfig()
    feature_labels: dict[str, str] = Field(default_factory=dict)


def load_app_config(path: Path) -> AppConfig:
    """Load and validate the YAML configuration file.

    Raises:
        ConfigurationError: if the file is missing, not valid YAML, or fails validation.
    """
    if not path.is_file():
        raise ConfigurationError(f"Config file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError(f"{path} must contain a mapping at the top level.")
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid configuration in {path}:\n{exc}") from exc


# --------------------------------------------------------------------------- #
# Cached accessors
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide :class:`Settings` (cached).

    Raises:
        ConfigurationError: with a human-friendly message if ``.env`` is incomplete.
    """
    try:
        return Settings()  # type: ignore[call-arg]  # database_url comes from the environment
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']).upper()}: {err['msg']}" for err in exc.errors()
        )
        raise ConfigurationError(
            f"Invalid environment configuration ({problems}). "
            f"Copy .env.example to .env and fill in the values (looked for {ENV_FILE})."
        ) from exc


@lru_cache(maxsize=1)
def get_app_config() -> AppConfig:
    """Return the validated YAML configuration (cached)."""
    return load_app_config(get_settings().config_path)
