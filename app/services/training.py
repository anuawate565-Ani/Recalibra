"""M4 - Training and tuning: leakage-safe CV, optional Optuna search, evaluation and orchestration.

Leakage rules enforced here:
* Every preprocessing step lives inside the sklearn Pipeline, so each CV fold fits it on
  that fold's training part only (cross_val_score clones the pipeline per fold).
* The final model is fitted on the TRAIN split only.
* The champion is chosen by train-set CV, never by the test score.
* The TEST split is scored once per candidate, after the model is frozen.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sqlalchemy import select
from sqlalchemy.orm import Session
from xgboost import XGBClassifier, XGBRegressor

from app.config import AppConfig, get_app_config, get_settings
from app.db.enums import ExperimentStatus, ModelTag, TaskType
from app.db.models import Dataset, Experiment, ModelVersion
from app.services.baseline import bin_edges_from, bin_proportions
from app.services.ingestion import load_column_kinds, load_dataset_frame
from app.services.preprocessing import (
    FeatureSchema,
    SplitData,
    build_model_pipeline,
    build_preprocessor,
    detect_leakage,
    encode_target,
    high_cardinality_columns,
    prepare_split,
    preprocessing_fingerprint,
)
from app.services.registry import (
    configure_mlflow,
    current_git_commit,
    log_candidate_run,
    register_model_version,
    registered_model_name,
    set_registry_tag,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)

CLASSIFICATION_ALGOS: tuple[str, ...] = ("logistic", "random_forest", "xgboost", "lightgbm")
REGRESSION_ALGOS: tuple[str, ...] = ("ridge", "random_forest", "xgboost", "lightgbm")


class TrainingError(RuntimeError):
    """Training could not run or failed. The message is safe to show to users."""


@dataclass(frozen=True)
class TrainingOptions:
    """Optional overrides; anything left as None comes from ``configs/config.yaml``."""

    models: tuple[str, ...] | None = None
    cv_folds: int | None = None
    tuning_enabled: bool | None = None
    trials: int | None = None
    timeout_sec: int | None = None


@dataclass(frozen=True)
class ResolvedOptions:
    """Final settings used for one training run."""

    models: tuple[str, ...]
    cv_folds: int
    tuning_enabled: bool
    trials: int
    timeout_sec: int


@dataclass
class CandidateResult:
    """Everything measured for one algorithm."""

    algo: str
    metric_name: str
    cv_mean: float
    cv_std: float
    internal_score: float  # higher is always better (= -RMSE for regression)
    test_metric: float
    test_metrics: dict[str, float]
    val_metrics: dict[str, float]
    best_params: dict[str, Any]
    pipeline: Pipeline
    train_time_sec: float
    latency_ms: float
    latency_p95_ms: float
    size_kb: float
    pred_reference: dict[str, Any]
    plot_paths: list[Path] = field(default_factory=list)


def resolve_options(
    options: TrainingOptions | None, cfg: AppConfig, task: TaskType
) -> ResolvedOptions:
    """Merge caller options with config defaults and validate them."""
    opts = options or TrainingOptions()
    allowed = CLASSIFICATION_ALGOS if task is TaskType.CLASSIFICATION else REGRESSION_ALGOS
    default_models = (
        cfg.models.classification if task is TaskType.CLASSIFICATION else cfg.models.regression
    )
    models = tuple(opts.models) if opts.models else tuple(default_models)
    unknown = [m for m in models if m not in allowed]
    if unknown:
        raise TrainingError(f"Algorithms {unknown} do not fit a {task.value} task.")
    cv_folds = opts.cv_folds or cfg.cv_folds
    if cv_folds < 2:
        raise TrainingError("cv_folds must be at least 2.")
    tuning = cfg.tuning.enabled if opts.tuning_enabled is None else opts.tuning_enabled
    return ResolvedOptions(
        models=models,
        cv_folds=cv_folds,
        tuning_enabled=tuning,
        trials=opts.trials or cfg.tuning.trials_initial,
        timeout_sec=opts.timeout_sec or cfg.tuning.timeout_sec,
    )


def make_estimator(algo: str, task: TaskType, params: dict[str, Any], random_state: int) -> Any:
    """Create an unfitted estimator for the algorithm and task."""
    is_cls = task is TaskType.CLASSIFICATION
    if algo == "logistic":
        return LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=random_state, **params
        )
    if algo == "ridge":
        return Ridge(**params)
    if algo == "random_forest":
        if is_cls:
            return RandomForestClassifier(
                class_weight="balanced", n_jobs=-1, random_state=random_state, **params
            )
        return RandomForestRegressor(n_jobs=-1, random_state=random_state, **params)
    if algo == "xgboost":
        if is_cls:
            return XGBClassifier(
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=-1,
                random_state=random_state,
                **params,
            )
        return XGBRegressor(tree_method="hist", n_jobs=-1, random_state=random_state, **params)
    if algo == "lightgbm":
        extra = {"class_weight": "balanced"} if is_cls else {}
        cls = LGBMClassifier if is_cls else LGBMRegressor
        return cls(
            subsample_freq=1,
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
            **extra,
            **params,
        )
    raise TrainingError(f"Unknown algorithm '{algo}'.")


def suggest_params(trial: optuna.Trial, algo: str) -> dict[str, Any]:
    """Optuna search space per algorithm (kept deliberately small)."""
    if algo == "logistic":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    if algo == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if algo == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
    if algo == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if algo == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    raise TrainingError(f"No search space for '{algo}'.")


def scoring_for(task: TaskType, n_classes: int) -> str:
    """sklearn scorer name. Regression uses negative RMSE so that higher is always better."""
    if task is TaskType.REGRESSION:
        return "neg_root_mean_squared_error"
    return "roc_auc" if n_classes == 2 else "roc_auc_ovr"


def metric_name_for(task: TaskType, n_classes: int) -> str:
    """Human name of the primary metric, also used as the key in metric dicts."""
    if task is TaskType.REGRESSION:
        return "rmse"
    return "roc_auc" if n_classes == 2 else "roc_auc_ovr"


def effective_folds(y_train: np.ndarray, task: TaskType, requested: int) -> int:
    """Reduce CV folds when the rarest class has fewer rows than requested folds."""
    if task is not TaskType.CLASSIFICATION:
        return requested
    _, counts = np.unique(y_train, return_counts=True)
    smallest = int(counts.min())
    if smallest < 2:
        raise TrainingError("A class has fewer than 2 training rows; cannot run cross-validation.")
    folds = min(requested, smallest)
    if folds < requested:
        logger.warning("Reduced CV folds to %d (smallest class has %d rows).", folds, smallest)
    return folds


def make_cv(task: TaskType, folds: int, random_state: int) -> Any:
    """Stratified K-fold for classification, plain K-fold for regression."""
    if task is TaskType.CLASSIFICATION:
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    return KFold(n_splits=folds, shuffle=True, random_state=random_state)


def classification_metrics(
    y_true: np.ndarray, scores: np.ndarray, n_classes: int
) -> dict[str, float]:
    """Accuracy, macro-F1, log-loss, and ROC-AUC (plus PR-AUC for binary tasks)."""
    y_pred = scores.argmax(axis=1)
    labels = list(range(n_classes))
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "log_loss": float(log_loss(y_true, scores, labels=labels)),
    }
    if n_classes == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, scores[:, 1]))
        metrics["pr_auc"] = float(average_precision_score(y_true, scores[:, 1]))
    else:
        metrics["roc_auc_ovr"] = float(
            roc_auc_score(y_true, scores, multi_class="ovr", labels=labels)
        )
    return metrics


def regression_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE and R^2."""
    return {
        "rmse": float(np.sqrt(np.mean((y_true - pred) ** 2))),
        "mae": float(mean_absolute_error(y_true, pred)),
        "r2": float(r2_score(y_true, pred)),
    }


def _confidence(proba: np.ndarray) -> np.ndarray:
    """Positive-class probability for binary, top probability for multiclass."""
    return proba[:, 1] if proba.shape[1] == 2 else proba.max(axis=1)


def prediction_reference(values: np.ndarray) -> dict[str, Any]:
    """Validation prediction distribution: the reference for prediction drift (PSI)."""
    edges = bin_edges_from(values)
    return {
        "source": "validation",
        "n": int(len(values)),
        "bin_edges": [float(e) for e in edges],
        "bin_proportions": [float(p) for p in bin_proportions(values, edges)],
    }


def measure_latency(pipeline: Pipeline, X: pd.DataFrame, samples: int = 200) -> tuple[float, float]:
    """Per-row prediction latency in ms: (mean, p95). Single-row calls, like real serving."""
    rows = X.head(min(samples, len(X)))
    pipeline.predict(rows.iloc[[0]])  # warm-up, not measured
    timings: list[float] = []
    for index in range(len(rows)):
        started = time.perf_counter()
        pipeline.predict(rows.iloc[[index]])
        timings.append((time.perf_counter() - started) * 1000.0)
    values = np.asarray(timings)
    return float(values.mean()), float(np.percentile(values, 95))


def model_size_kb(pipeline: Pipeline) -> float:
    """Serialized size of the whole pipeline in KB."""
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    return buffer.tell() / 1024.0


def save_plots(
    task: TaskType, y_true: np.ndarray, scores: np.ndarray, out_dir: Path, prefix: str
) -> list[Path]:
    """Save evaluation plots on the TEST split (confusion matrix, ROC, PR or pred-vs-actual)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        PrecisionRecallDisplay,
        RocCurveDisplay,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    def _save(fig: Any, name: str) -> None:
        path = out_dir / f"{prefix}_{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)

    if task is TaskType.REGRESSION:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_true, scores, s=12, alpha=0.6)
        ax.set_xlabel("actual")
        ax.set_ylabel("predicted")
        ax.set_title("Predicted vs actual (test)")
        _save(fig, "pred_vs_actual")
        return paths

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, scores.argmax(axis=1), ax=ax, colorbar=False)
    ax.set_title("Confusion matrix (test)")
    _save(fig, "confusion_matrix")
    if scores.shape[1] == 2:
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_predictions(y_true, scores[:, 1], ax=ax)
        ax.set_title("ROC curve (test)")
        _save(fig, "roc")
        fig, ax = plt.subplots(figsize=(5, 4))
        PrecisionRecallDisplay.from_predictions(y_true, scores[:, 1], ax=ax)
        ax.set_title("Precision-recall (test)")
        _save(fig, "pr")
    return paths


def _tune(
    algo: str,
    build: Any,
    split: SplitData,
    cv: Any,
    scoring: str,
    options: ResolvedOptions,
    random_state: int,
) -> dict[str, Any]:
    """Optuna TPE search on TRAIN-only cross-validation."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state)
    )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, algo)
        scores = cross_val_score(
            build(params), split.X_train, split.y_train, cv=cv, scoring=scoring
        )
        return float(np.mean(scores))

    study.optimize(
        objective,
        n_trials=options.trials,
        timeout=options.timeout_sec,
        show_progress_bar=False,
    )
    if not study.trials:
        raise TrainingError(f"Tuning for '{algo}' produced no trials (timeout too small?).")
    return dict(study.best_params)


def train_candidate(
    *,
    algo: str,
    task: TaskType,
    preprocessor: ColumnTransformer,
    split: SplitData,
    options: ResolvedOptions,
    n_classes: int,
    random_state: int,
    plots_dir: Path,
    prefix: str,
) -> CandidateResult:
    """Tune (optional), cross-validate on TRAIN, fit on TRAIN, then score VAL and TEST once."""
    is_cls = task is TaskType.CLASSIFICATION
    scoring = scoring_for(task, n_classes)
    metric_name = metric_name_for(task, n_classes)
    folds = effective_folds(split.y_train, task, options.cv_folds)
    cv = make_cv(task, folds, random_state)
    started = time.perf_counter()

    def build(params: dict[str, Any]) -> Pipeline:
        estimator = make_estimator(algo, task, params, random_state)
        return build_model_pipeline(estimator, clone(preprocessor))

    best_params: dict[str, Any] = {}
    if options.tuning_enabled:
        best_params = _tune(algo, build, split, cv, scoring, options, random_state)

    cv_raw = cross_val_score(
        build(best_params), split.X_train, split.y_train, cv=cv, scoring=scoring
    )
    display_cv = cv_raw if is_cls else -cv_raw

    pipeline = build(best_params)
    pipeline.fit(split.X_train, split.y_train)
    train_time = time.perf_counter() - started

    if is_cls:
        val_scores = pipeline.predict_proba(split.X_val)
        test_scores = pipeline.predict_proba(split.X_test)
        val_metrics = classification_metrics(split.y_val, val_scores, n_classes)
        test_metrics = classification_metrics(split.y_test, test_scores, n_classes)
        reference = prediction_reference(_confidence(val_scores))
        plot_scores = test_scores
    else:
        val_scores = pipeline.predict(split.X_val)
        test_scores = pipeline.predict(split.X_test)
        val_metrics = regression_metrics(split.y_val, val_scores)
        test_metrics = regression_metrics(split.y_test, test_scores)
        reference = prediction_reference(val_scores)
        plot_scores = test_scores

    latency_mean, latency_p95 = measure_latency(pipeline, split.X_test)
    result = CandidateResult(
        algo=algo,
        metric_name=metric_name,
        cv_mean=float(display_cv.mean()),
        cv_std=float(display_cv.std()),
        internal_score=float(np.mean(cv_raw)),
        test_metric=float(test_metrics[metric_name]),
        test_metrics=test_metrics,
        val_metrics=val_metrics,
        best_params=best_params,
        pipeline=pipeline,
        train_time_sec=float(train_time),
        latency_ms=latency_mean,
        latency_p95_ms=latency_p95,
        size_kb=model_size_kb(pipeline),
        pred_reference=reference,
    )
    result.plot_paths = save_plots(task, split.y_test, plot_scores, plots_dir, prefix)
    logger.info(
        "Candidate trained",
        extra={"algo": algo, "cv_mean": result.cv_mean, "test": result.test_metric},
    )
    return result


def run_training(
    db: Session, dataset_id: int, options: TrainingOptions | None = None
) -> Experiment:
    """Full training flow for one dataset: leakage checks, split, candidates, MLflow, DB rows.

    Commits progress as it goes. On failure the experiment is marked ``failed`` and
    :class:`TrainingError` is raised.
    """
    cfg = get_app_config()
    settings = get_settings()
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise TrainingError(f"Dataset {dataset_id} not found.")
    task = TaskType(dataset.task_type)
    resolved = resolve_options(options, cfg, task)

    frame = load_dataset_frame(dataset)
    leakage = detect_leakage(frame, dataset.target, load_column_kinds(dataset), task)
    schema: FeatureSchema = leakage.features
    if not schema.columns:
        raise TrainingError("No usable feature columns remain after validation and leakage checks.")
    y, label_mapping = encode_target(frame[dataset.target], task)
    n_classes = len(label_mapping) if label_mapping else 0
    if task is TaskType.CLASSIFICATION and n_classes < 2:
        raise TrainingError("Classification needs at least 2 classes.")

    experiment = Experiment(
        dataset_id=dataset.id,
        status=ExperimentStatus.RUNNING.value,
        progress=0.0,
        config_json={
            "task_type": task.value,
            "models": list(resolved.models),
            "cv_folds": resolved.cv_folds,
            "tuning_enabled": resolved.tuning_enabled,
            "trials": resolved.trials,
            "timeout_sec": resolved.timeout_sec,
            "random_state": cfg.random_state,
        },
    )
    db.add(experiment)
    db.commit()
    experiment_id = experiment.id
    registered_name = registered_model_name(dataset.name)

    try:
        configure_mlflow()
        split = prepare_split(frame, schema, y, task, cfg.split, cfg.random_state)
        high_card = high_cardinality_columns(split.X_train, schema.categorical)
        preprocessor = build_preprocessor(schema, high_card)
        fingerprint = preprocessing_fingerprint(schema, high_card)
        scoring = scoring_for(task, n_classes)
        folds = effective_folds(split.y_train, task, resolved.cv_folds)
        plots_dir = settings.plots_dir / f"experiment_{experiment_id}"

        candidates: list[CandidateResult] = []
        for index, algo in enumerate(resolved.models, start=1):
            logger.info("Training candidate", extra={"experiment_id": experiment_id, "algo": algo})
            candidates.append(
                train_candidate(
                    algo=algo,
                    task=task,
                    preprocessor=preprocessor,
                    split=split,
                    options=resolved,
                    n_classes=n_classes,
                    random_state=cfg.random_state,
                    plots_dir=plots_dir,
                    prefix=algo,
                )
            )
            experiment.progress = round(index / (len(resolved.models) + 1), 3)
            db.commit()

        winner = max(candidates, key=lambda c: c.internal_score)
        has_champion = (
            db.scalar(
                select(ModelVersion.id)
                .where(
                    ModelVersion.registered_name == registered_name,
                    ModelVersion.tag == ModelTag.CHAMPION.value,
                )
                .limit(1)
            )
            is not None
        )
        git_commit = current_git_commit()
        now = datetime.now(UTC)

        for candidate in candidates:
            is_champion = candidate is winner and not has_champion
            tag = ModelTag.CHAMPION.value if is_champion else ModelTag.CHALLENGER.value
            lineage = {
                "task_type": task.value,
                "dataset_id": dataset.id,
                "dataset_sha256": dataset.sha256,
                "features": {
                    "numeric": list(schema.numeric),
                    "categorical": list(schema.categorical),
                },
                "dropped_columns": leakage.dropped,
                "leakage_warnings": leakage.warnings,
                "label_mapping": label_mapping,
                "split": split.sizes,
                "stratified": split.stratified,
                "cv_folds": folds,
                "scoring": scoring,
                "random_state": cfg.random_state,
                "preprocessing_hash": fingerprint,
                "git_commit": git_commit,
                "registered_name": registered_name,
            }
            metrics = {
                "cv_mean": candidate.cv_mean,
                "cv_std": candidate.cv_std,
                f"test_{candidate.metric_name}": candidate.test_metric,
                "latency_ms": candidate.latency_ms,
                "latency_p95_ms": candidate.latency_p95_ms,
                "size_kb": candidate.size_kb,
                **{f"test_{k}": v for k, v in candidate.test_metrics.items()},
                **{f"val_{k}": v for k, v in candidate.val_metrics.items()},
            }
            run_id, model_uri = log_candidate_run(
                run_name=f"exp{experiment_id}-{candidate.algo}",
                pipeline=candidate.pipeline,
                params=candidate.best_params,
                metrics=metrics,
                tags={"algo": candidate.algo, "task": task.value, "recalibra_tag": tag},
                artifact_paths=candidate.plot_paths,
            )
            version = register_model_version(model_uri, registered_name)
            set_registry_tag(registered_name, version, tag)
            db.add(
                ModelVersion(
                    experiment_id=experiment.id,
                    registered_name=registered_name,
                    algo=candidate.algo,
                    version=version,
                    mlflow_run_id=run_id,
                    metric_name=candidate.metric_name,
                    cv_mean=candidate.cv_mean,
                    cv_std=candidate.cv_std,
                    test_score=candidate.test_metric,
                    latency_ms=candidate.latency_ms,
                    size_kb=candidate.size_kb,
                    train_time_sec=candidate.train_time_sec,
                    params_json=candidate.best_params,
                    metrics_json={
                        "val": candidate.val_metrics,
                        "test": candidate.test_metrics,
                        "pred_baseline": candidate.pred_reference,
                        "latency_p95_ms": candidate.latency_p95_ms,
                    },
                    lineage_json=lineage,
                    tag=tag,
                    promoted_at=now if is_champion else None,
                )
            )

        experiment.status = ExperimentStatus.DONE.value
        experiment.progress = 1.0
        experiment.finished_at = now
        db.commit()
        logger.info(
            "Training finished",
            extra={
                "experiment_id": experiment_id,
                "winner": winner.algo,
                "models": len(candidates),
            },
        )
    except Exception as exc:
        logger.exception("Training failed", extra={"experiment_id": experiment_id})
        db.rollback()
        failed = db.get(Experiment, experiment_id)
        if failed is not None:
            failed.status = ExperimentStatus.FAILED.value
            failed.error_message = str(exc)[:2000]
            failed.finished_at = datetime.now(UTC)
            db.commit()
        raise TrainingError(f"Training failed: {exc}") from exc
    return experiment
