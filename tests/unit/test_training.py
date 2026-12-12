"""Unit tests for M4 training (no database; plots go to a temp folder)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from app.config import PROJECT_ROOT, SplitConfig, load_app_config
from app.db.enums import TaskType
from app.services.preprocessing import (
    FeatureSchema,
    build_preprocessor,
    encode_target,
    prepare_split,
)
from app.services.training import (
    CLASSIFICATION_ALGOS,
    REGRESSION_ALGOS,
    ResolvedOptions,
    TrainingError,
    TrainingOptions,
    make_estimator,
    resolve_options,
    train_candidate,
)

CLF = TaskType.CLASSIFICATION
REG = TaskType.REGRESSION


def _options(models: list[str], tuning: bool = False, trials: int = 3) -> ResolvedOptions:
    return ResolvedOptions(
        models=tuple(models), cv_folds=3, tuning_enabled=tuning, trials=trials, timeout_sec=60
    )


def _prepare(df: pd.DataFrame, task: TaskType):
    cats = ("cat",) if "cat" in df.columns else ()
    schema = FeatureSchema(
        numeric=tuple(c for c in df.columns if c.startswith("f")), categorical=cats
    )
    y, _ = encode_target(df["target"], task)
    split = prepare_split(df, schema, y, task, SplitConfig(), 42)
    return split, build_preprocessor(schema)


@pytest.mark.parametrize("algo", CLASSIFICATION_ALGOS)
def test_each_classifier_trains_and_clears_quality_gate(clf_frame, algo, tmp_path: Path) -> None:
    split, prep = _prepare(clf_frame, CLF)
    result = train_candidate(
        algo=algo,
        task=CLF,
        preprocessor=prep,
        split=split,
        options=_options([algo]),
        n_classes=2,
        random_state=42,
        plots_dir=tmp_path,
        prefix=algo,
    )
    assert result.metric_name == "roc_auc"
    assert result.test_metric > 0.7
    assert result.latency_ms > 0
    assert result.size_kb > 0
    assert len(result.plot_paths) == 3
    assert all(p.is_file() for p in result.plot_paths)
    assert result.pred_reference["bin_proportions"]


@pytest.mark.parametrize("algo", REGRESSION_ALGOS)
def test_each_regressor_beats_predicting_the_mean(reg_frame, algo, tmp_path: Path) -> None:
    split, prep = _prepare(reg_frame, REG)
    result = train_candidate(
        algo=algo,
        task=REG,
        preprocessor=prep,
        split=split,
        options=_options([algo]),
        n_classes=0,
        random_state=42,
        plots_dir=tmp_path,
        prefix=algo,
    )
    assert result.metric_name == "rmse"
    assert result.test_metric < float(reg_frame["target"].std())


def test_optuna_tuning_returns_best_params(clf_frame, tmp_path: Path) -> None:
    split, prep = _prepare(clf_frame, CLF)
    result = train_candidate(
        algo="logistic",
        task=CLF,
        preprocessor=prep,
        split=split,
        options=_options(["logistic"], tuning=True, trials=4),
        n_classes=2,
        random_state=42,
        plots_dir=tmp_path,
        prefix="logistic",
    )
    assert "C" in result.best_params


def test_make_estimator_types() -> None:
    assert type(make_estimator("xgboost", CLF, {}, 42)).__name__ == "XGBClassifier"
    assert type(make_estimator("lightgbm", REG, {}, 42)).__name__ == "LGBMRegressor"
    assert type(make_estimator("ridge", REG, {}, 42)).__name__ == "Ridge"


def test_resolve_options_uses_config_defaults_and_rejects_wrong_algos() -> None:
    cfg = load_app_config(PROJECT_ROOT / "configs" / "config.yaml")
    resolved = resolve_options(None, cfg, REG)
    assert resolved.models == ("ridge", "random_forest", "xgboost", "lightgbm")
    assert resolved.cv_folds == 5
    with pytest.raises(TrainingError):
        resolve_options(TrainingOptions(models=("ridge",)), cfg, CLF)
