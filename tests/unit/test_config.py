"""Unit tests for app/config.py (no database needed)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import (
    DEFAULT_MLFLOW_TRACKING_URI,
    PROJECT_ROOT,
    AppConfig,
    ConfigurationError,
    HealthWeights,
    Settings,
    load_app_config,
)

VALID_URL = "postgresql+psycopg://user:secret@db.example.supabase.co:5432/postgres?sslmode=require"


def make_settings(**overrides: object) -> Settings:
    """Build Settings without reading the real .env file."""
    values: dict[str, object] = {"database_url": VALID_URL}
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def test_default_yaml_loads_and_matches_blueprint() -> None:
    cfg = load_app_config(PROJECT_ROOT / "configs" / "config.yaml")
    assert cfg.random_state == 42
    assert cfg.cv_folds == 5
    assert cfg.drift.window_size == 500
    assert cfg.drift.psi_critical == 0.25
    assert cfg.health.weights.data == 0.4
    assert cfg.health.weights.prediction == 0.2
    assert cfg.health.weights.performance == 0.4
    assert cfg.retrain.min_improvement == 0.005
    assert cfg.models.classification == ["logistic", "random_forest", "xgboost", "lightgbm"]
    assert cfg.models.regression == ["ridge", "random_forest", "xgboost", "lightgbm"]


def test_health_weights_must_sum_to_one() -> None:
    with pytest.raises(ValidationError):
        HealthWeights(data=0.5, prediction=0.5, performance=0.5)


def test_unknown_yaml_key_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "models: {classification: [logistic], regression: [ridge]}\nnot_a_real_key: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_app_config(bad)


def test_missing_yaml_raises_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        load_app_config(tmp_path / "nope.yaml")


def test_threshold_ordering_is_enforced() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate(
            {
                "models": {"classification": ["logistic"], "regression": ["ridge"]},
                "drift": {"psi_warning": 0.3, "psi_critical": 0.25},
            }
        )


def test_valid_database_url_is_accepted_and_password_is_masked() -> None:
    settings = make_settings()
    assert "secret" not in settings.safe_database_url
    assert "secret" not in repr(settings)
    assert settings.database_url.get_secret_value() == VALID_URL


@pytest.mark.parametrize(
    "bad_url",
    [
        "sqlite:///dev.db",
        "postgresql://user:pw@host:5432/postgres",
        "postgresql+psycopg2://user:pw@host:5432/postgres",
        "",
    ],
)
def test_non_psycopg_database_urls_are_rejected(bad_url: str) -> None:
    with pytest.raises(ValidationError):
        make_settings(database_url=bad_url)


def test_relative_paths_resolve_against_project_root() -> None:
    settings = make_settings(artifacts_dir="my_artifacts")
    assert settings.artifacts_dir == (PROJECT_ROOT / "my_artifacts").resolve()
    assert settings.datasets_dir == settings.artifacts_dir / "datasets"


def test_ensure_directories_creates_folders(tmp_path: Path) -> None:
    settings = make_settings(artifacts_dir=str(tmp_path / "art"))
    settings.ensure_directories()
    for folder in (
        settings.datasets_dir,
        settings.baselines_dir,
        settings.plots_dir,
        settings.shap_dir,
        settings.models_dir,
    ):
        assert folder.is_dir()


def test_max_upload_bytes() -> None:
    assert make_settings(max_upload_mb=2).max_upload_bytes == 2 * 1024 * 1024


def test_mlflow_tracking_uri_reads_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", VALID_URL)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:////tmp/custom-mlflow.db")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.mlflow_tracking_uri == "sqlite:////tmp/custom-mlflow.db"


@pytest.mark.parametrize("raw_uri", [None, "", "   "])
def test_mlflow_tracking_uri_falls_back_to_database_url(
    monkeypatch: pytest.MonkeyPatch, raw_uri: str | None
) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    settings = make_settings(mlflow_tracking_uri=raw_uri)
    assert settings.mlflow_tracking_uri == VALID_URL


def test_default_mlflow_tracking_uri_is_tmp_sqlite() -> None:
    assert DEFAULT_MLFLOW_TRACKING_URI == "sqlite:////tmp/mlflow.db"
    assert "sqlite:///mlflow.db" not in DEFAULT_MLFLOW_TRACKING_URI
