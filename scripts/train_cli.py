"""Command-line demo: ingest -> baseline -> train, then print the leaderboard.

Run from the project root, for example:
    python -m scripts.train_cli --sample breast_cancer --no-tuning
    python -m scripts.train_cli --sample diabetes --trials 10
    python -m scripts.train_cli --file my_data.csv --target churn --name telco
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from sklearn.datasets import load_breast_cancer, load_diabetes
from sqlalchemy import select

from app.config import ConfigurationError, get_app_config, get_settings
from app.db.enums import TaskType
from app.db.models import ModelVersion
from app.db.session import (
    DatabaseConnectionError,
    check_connection,
    dispose_engine,
    init_db,
    session_scope,
)
from app.services.baseline import create_dataset_baseline
from app.services.ingestion import IngestionError, ingest_dataset
from app.services.training import TrainingError, TrainingOptions, run_training
from app.utils.logger import configure_logging, get_logger

SAMPLES: dict[str, Any] = {"breast_cancer": load_breast_cancer, "diabetes": load_diabetes}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recalibra: ingest, baseline and train.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sample", choices=sorted(SAMPLES), help="built-in sklearn dataset")
    source.add_argument("--file", help="path to a .csv or .xlsx file")
    parser.add_argument("--target", default="target", help="target column name")
    parser.add_argument("--name", help="dataset name (defaults to sample or file name)")
    parser.add_argument("--task", choices=["classification", "regression"])
    parser.add_argument("--models", help="comma separated, e.g. logistic,xgboost")
    parser.add_argument("--no-tuning", action="store_true", help="skip Optuna search")
    parser.add_argument("--trials", type=int, help="Optuna trials per algorithm")
    return parser.parse_args(argv)


def _load_source(args: argparse.Namespace) -> tuple[str, str, bytes]:
    """Return ``(dataset_name, file_name, bytes)`` for the chosen source."""
    if args.sample:
        frame = SAMPLES[args.sample](as_frame=True).frame
        content = frame.to_csv(index=False).encode("utf-8")
        return args.name or args.sample, f"{args.sample}.csv", content
    path = Path(args.file)
    return args.name or path.stem, path.name, path.read_bytes()


def print_leaderboard(versions: list[ModelVersion]) -> None:
    """Print one row per candidate, best first."""
    if not versions:
        print("No model versions were produced.")
        return
    metric = versions[0].metric_name
    higher_is_better = metric != "rmse"
    ordered = sorted(versions, key=lambda v: v.cv_mean or 0.0, reverse=higher_is_better)
    header = (
        f"{'algo':<15}{'cv_' + metric:>12}{'cv_std':>10}{'test_' + metric:>14}"
        f"{'latency_ms':>12}{'size_kb':>10}  tag"
    )
    print("\n" + header)
    print("-" * len(header))
    for v in ordered:
        print(
            f"{v.algo:<15}{v.cv_mean:>12.4f}{v.cv_std:>10.4f}{v.test_score:>14.4f}"
            f"{v.latency_ms:>12.3f}{v.size_kb:>10.1f}  {v.tag}"
        )


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    logger = get_logger("scripts.train_cli")
    try:
        get_app_config()
        check_connection()
        init_db()
    except (ConfigurationError, DatabaseConnectionError) as exc:
        print(f"[SETUP ERROR] {exc}")
        return 2

    try:
        name, filename, content = _load_source(args)
        task = TaskType(args.task) if args.task else None
        with session_scope() as db:
            dataset, profile = ingest_dataset(
                db,
                name=name,
                filename=filename,
                content=content,
                target=args.target,
                task_type=task,
            )
            dataset_id = dataset.id
            create_dataset_baseline(db, dataset_id)
        for warning in profile.warnings:
            print(f"WARNING: {warning}")

        options = TrainingOptions(
            models=tuple(args.models.split(",")) if args.models else None,
            tuning_enabled=False if args.no_tuning else None,
            trials=args.trials,
        )
        with session_scope() as db:
            experiment = run_training(db, dataset_id, options)
            versions = list(
                db.scalars(
                    select(ModelVersion).where(ModelVersion.experiment_id == experiment.id)
                ).all()
            )
        logger.info("Done", extra={"dataset_id": dataset_id, "experiment_id": experiment.id})
        print(f"\nDataset id={dataset_id}, experiment id={experiment.id}, task={profile.task_type}")
        print_leaderboard(versions)
    except (IngestionError, TrainingError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    finally:
        dispose_engine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
