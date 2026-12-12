"""Unit tests for PSI, KS, chi-square, performance drift, feature importance and health."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.config import HealthWeights
from app.db.enums import HealthStatus
from app.services.baseline import bin_edges_from, bin_proportions
from app.services.drift import (
    categorical_psi,
    chi_square_p_value,
    ks_test,
    numeric_psi,
    performance_drop,
    performance_metric,
    prediction_psi,
    psi,
    psi_status,
)
from app.services.features import feature_importance_by_raw, raw_feature_of
from app.services.health import (
    AlertCandidate,
    build_alert_candidates,
    effective_weights,
    health_score,
    is_within_window,
    penalty,
    status_for,
)
from app.services.preprocessing import FeatureSchema, build_model_pipeline, build_preprocessor

WEIGHTS = HealthWeights(data=0.4, prediction=0.2, performance=0.4)


def test_psi_matches_hand_computed_value() -> None:
    # (0.25-0.5)*ln(0.5) + (0.75-0.5)*ln(1.5)
    assert psi([0.5, 0.5], [0.25, 0.75]) == pytest.approx(0.274653, abs=1e-5)


def test_psi_of_identical_distributions_is_zero() -> None:
    assert psi([0.1, 0.9], [0.1, 0.9]) == pytest.approx(0.0, abs=1e-12)


def test_psi_zero_fix_keeps_result_finite() -> None:
    assert math.isfinite(psi([0.0, 1.0], [1.0, 0.0]))


def test_numeric_psi_detects_a_shift() -> None:
    train = np.linspace(0, 1, 1000)
    edges = bin_edges_from(train)
    expected = bin_proportions(train, edges)
    assert numeric_psi(expected, edges, np.linspace(0, 1, 500)) < 0.01
    assert numeric_psi(expected, edges, np.full(200, 0.99)) > 0.25


def test_numeric_psi_ignores_missing_values_and_returns_none_when_empty() -> None:
    edges = [0.5]
    assert numeric_psi([0.5, 0.5], edges, [np.nan, np.nan]) is None


def test_ks_test_separates_same_and_shifted_samples() -> None:
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 500)
    _, p_same = ks_test(reference, rng.normal(0, 1, 500))
    _, p_shift = ks_test(reference, rng.normal(2, 1, 500))
    assert p_same > 0.05
    assert p_shift < 0.05


def test_categorical_psi_reports_unseen_share() -> None:
    value_psi, unseen = categorical_psi({"a": 0.5, "b": 0.5}, 0.0, ["a"] * 50 + ["zzz"] * 50)
    assert unseen == pytest.approx(0.5)
    assert value_psi > 0.25


def test_chi_square_p_value_is_small_for_strong_mismatch() -> None:
    p_value = chi_square_p_value({"a": 0.5, "b": 0.5}, 0.0, ["a"] * 180 + ["b"] * 20)
    assert p_value is not None and p_value < 0.05


def test_prediction_psi_uses_stored_validation_reference() -> None:
    val = np.linspace(0.0, 1.0, 500)
    edges = bin_edges_from(val)
    props = bin_proportions(val, edges)
    assert prediction_psi(edges, props, np.full(100, 0.99)) > 0.25


def test_performance_metric_and_drop() -> None:
    assert performance_metric("roc_auc", np.array([1.0, 1.0]), np.array([0.2, 0.9])) is None
    auc = performance_metric("roc_auc", np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]))
    assert auc == pytest.approx(1.0)
    assert performance_drop("roc_auc", 0.95, 0.85) == pytest.approx(0.10)
    assert performance_drop("roc_auc", 0.85, 0.95) == 0.0
    assert performance_drop("rmse", 10.0, 12.0) == pytest.approx(0.2)


def test_psi_status_thresholds() -> None:
    assert psi_status(0.05, 0.10, 0.25) == "stable"
    assert psi_status(0.15, 0.10, 0.25) == "moderate"
    assert psi_status(0.30, 0.10, 0.25) == "significant"
    assert psi_status(None, 0.10, 0.25) == "unknown"


def test_raw_feature_mapping_handles_one_hot_names() -> None:
    raw = ("age", "city")
    assert raw_feature_of("age", raw) == "age"
    assert raw_feature_of("city_Pune", raw) == "city"


def test_feature_importance_sums_to_one_per_raw_feature() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"f0": rng.normal(size=300), "cat": rng.choice(["a", "b", "c"], size=300)})
    y = (X["f0"] > 0).astype(int)
    schema = FeatureSchema(numeric=("f0",), categorical=("cat",))
    pipeline = build_model_pipeline(
        LogisticRegression(max_iter=500), build_preprocessor(schema)
    ).fit(X, y)
    importance = feature_importance_by_raw(pipeline, schema)
    assert set(importance) == {"f0", "cat"}
    assert sum(importance.values()) == pytest.approx(1.0)
    assert importance["f0"] > importance["cat"]


def test_penalty_scales_and_caps() -> None:
    assert penalty(0.125, 0.25) == pytest.approx(50.0)
    assert penalty(1.0, 0.25) == 100.0
    assert penalty(-0.1, 0.25) == 0.0


def test_health_score_follows_blueprint_formula() -> None:
    # 100 - (0.4*40 + 0.2*20 + 0.4*60) = 56
    assert health_score(40, 20, 60, WEIGHTS, perf_available=True) == pytest.approx(56.0)


def test_health_score_without_labels_renormalizes_weights() -> None:
    w_data, w_pred, w_perf = effective_weights(WEIGHTS, perf_available=False)
    assert w_data == pytest.approx(0.6667, abs=1e-4)
    assert w_pred == pytest.approx(0.3333, abs=1e-4)
    assert w_perf == 0.0
    assert health_score(40, 20, 99, WEIGHTS, perf_available=False) == pytest.approx(66.67, abs=0.01)


def test_status_mapping() -> None:
    assert status_for(85, 60, 80) is HealthStatus.HEALTHY
    assert status_for(70, 60, 80) is HealthStatus.WARNING
    assert status_for(50, 60, 80) is HealthStatus.CRITICAL


def test_alert_rules_fire_for_each_condition() -> None:
    candidates = build_alert_candidates(
        model_version_id=7,
        score=50.0,
        feature_psi={"mean radius": 0.31, "age": 0.05, "city": None},
        perf_drop=0.12,
        unseen_shares={"city": 0.10},
        critical_below=60,
        psi_critical=0.25,
        perf_critical=0.10,
        unseen_warning=0.05,
    )
    keys = {c.dedupe_key for c in candidates}
    assert keys == {"7:health", "7:psi:mean radius", "7:performance", "7:unseen:city"}
    severities = {c.dedupe_key: c.severity for c in candidates}
    assert severities["7:health"] == "critical"
    assert severities["7:psi:mean radius"] == "warning"
    assert all(isinstance(c, AlertCandidate) for c in candidates)


def test_no_alerts_when_everything_is_healthy() -> None:
    candidates = build_alert_candidates(
        model_version_id=1,
        score=95.0,
        feature_psi={"a": 0.01},
        perf_drop=0.0,
        unseen_shares={},
        critical_below=60,
        psi_critical=0.25,
        perf_critical=0.10,
        unseen_warning=0.05,
    )
    assert candidates == []


def test_dedupe_window_check() -> None:
    from datetime import UTC, datetime, timedelta

    now = datetime(2026, 1, 2, tzinfo=UTC)
    window = timedelta(hours=24)
    assert is_within_window(now - timedelta(hours=3), now, window)
    assert not is_within_window(now - timedelta(hours=25), now, window)
