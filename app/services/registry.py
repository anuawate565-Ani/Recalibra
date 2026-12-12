"""M5 (part 1) - MLflow tracking and Model Registry wrapper.

Phase 2 scope: every candidate becomes an MLflow run (params, metrics, plots, model) and
a registered model version. Promotion and rollback rules come in Phase 3.
"""

from __future__ import annotations

import inspect
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from app.config import PROJECT_ROOT, get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

MLFLOW_EXPERIMENT_NAME = "recalibra"
REGISTRY_TAG_KEY = "recalibra_tag"
MODEL_ARTIFACT_PATH = "model"


def configure_mlflow(tracking_uri: str | None = None) -> None:
    """Point MLflow at the tracking store (from ``.env`` unless a URI is given)."""
    uri = tracking_uri or get_settings().mlflow_tracking_uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    logger.info("MLflow configured", extra={"tracking_uri": uri})


def registered_model_name(dataset_name: str) -> str:
    """Registry name for a dataset, e.g. ``"Breast Cancer"`` -> ``"recalibra_breast_cancer"``."""
    slug = re.sub(r"[^a-z0-9]+", "_", dataset_name.lower()).strip("_") or "dataset"
    return f"recalibra_{slug}"[:200]


def current_git_commit() -> str | None:
    """Current git commit for lineage, or None when the project is not a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _log_sklearn_model(pipeline: Pipeline) -> Any:
    """Log a sklearn model; MLflow 3 renamed ``artifact_path`` to ``name``."""
    parameters = inspect.signature(mlflow.sklearn.log_model).parameters
    # cloudpickle keeps our custom transformers loadable. Skops would reject sklearn internals
    # (e.g. tree structures) one by one. Only load models from your own tracking store.
    extra: dict[str, Any] = {}
    if "serialization_format" in parameters:
        extra["serialization_format"] = "cloudpickle"
    if "name" in parameters:
        return mlflow.sklearn.log_model(pipeline, name=MODEL_ARTIFACT_PATH, **extra)
    return mlflow.sklearn.log_model(pipeline, artifact_path=MODEL_ARTIFACT_PATH, **extra)


def log_candidate_run(
    *,
    run_name: str,
    pipeline: Pipeline,
    params: dict[str, Any],
    metrics: dict[str, Any],
    tags: dict[str, Any],
    artifact_paths: list[Path],
) -> tuple[str, str]:
    """Log one candidate as an MLflow run.

    Returns:
        ``(run_id, model_uri)``; the model URI is used to register the version.
    """
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({key: str(value)[:500] for key, value in params.items()})
        finite = {
            key: float(value)
            for key, value in metrics.items()
            if value is not None and math.isfinite(float(value))
        }
        mlflow.log_metrics(finite)
        mlflow.set_tags({key: str(value) for key, value in tags.items()})
        for path in artifact_paths:
            if Path(path).is_file():
                mlflow.log_artifact(str(path))
        model_info = _log_sklearn_model(pipeline)
        return run.info.run_id, model_info.model_uri


def register_model_version(model_uri: str, registered_name: str) -> int:
    """Register a logged model under ``registered_name`` and return its version number."""
    result = mlflow.register_model(model_uri=model_uri, name=registered_name)
    return int(result.version)


def set_registry_tag(registered_name: str, version: int, tag: str) -> None:
    """Store the champion / challenger / archived tag on an MLflow model version."""
    MlflowClient().set_model_version_tag(registered_name, str(version), REGISTRY_TAG_KEY, tag)
