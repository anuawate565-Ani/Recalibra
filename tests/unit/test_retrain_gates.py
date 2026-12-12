"""Unit tests for the promotion gates and the time-ordered holdout split."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import RetrainConfig
from app.services.retrain import evaluate_gates, time_split

CFG = RetrainConfig(
    min_improvement=0.005, max_p95_latency_ms=100, max_model_size_mb=50, holdout_fraction=0.2
)


def test_all_gates_pass() -> None:
    result = evaluate_gates(
        metric_name="roc_auc",
        champion_metric=0.90,
        challenger_metric=0.91,
        p95_latency_ms=12.0,
        size_mb=2.0,
        cfg=CFG,
    )
    assert result.passed
    assert result.improvement == pytest.approx(0.01)
    assert result.reasons == []


def test_small_improvement_is_rejected() -> None:
    result = evaluate_gates(
        metric_name="roc_auc",
        champion_metric=0.900,
        challenger_metric=0.902,
        p95_latency_ms=5.0,
        size_mb=1.0,
        cfg=CFG,
    )
    assert not result.passed
    assert any("improvement" in reason for reason in result.reasons)


def test_latency_and_size_are_hard_gates() -> None:
    result = evaluate_gates(
        metric_name="roc_auc",
        champion_metric=0.80,
        challenger_metric=0.95,
        p95_latency_ms=150.0,
        size_mb=60.0,
        cfg=CFG,
    )
    assert not result.passed
    assert len(result.reasons) == 2


def test_rmse_improvement_is_relative() -> None:
    result = evaluate_gates(
        metric_name="rmse",
        champion_metric=100.0,
        challenger_metric=99.0,
        p95_latency_ms=5.0,
        size_mb=1.0,
        cfg=CFG,
    )
    assert result.improvement == pytest.approx(0.01)
    assert result.passed


def test_time_split_keeps_latest_rows_as_holdout() -> None:
    train_idx, hold_idx = time_split(100, 0.2)
    assert len(hold_idx) == 20
    assert np.array_equal(hold_idx, np.arange(80, 100))
    assert train_idx.max() < hold_idx.min()


def test_time_split_always_keeps_one_holdout_row() -> None:
    _, hold_idx = time_split(3, 0.01)
    assert len(hold_idx) == 1
