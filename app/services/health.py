"""M8 - Health score, status and alert rules (blueprint Section 10.3 and M8).

Pure functions only (no database) except ``persist_alerts``, so the math is easy to test.

Penalty scale: each penalty is ``min(100, value / threshold * 100)``.
    data_penalty = mean PSI of top features / psi_critical
    pred_penalty = prediction PSI / psi_critical
    perf_penalty = performance drop / perf_critical
    health = 100 - (w_data * data_penalty + w_pred * pred_penalty + w_perf * perf_penalty)
If no labels exist yet, perf is unknown: weights are re-normalized (data 0.67, pred 0.33).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import HealthWeights
from app.db.enums import AlertSeverity, HealthStatus
from app.db.models import Alert
from app.utils.logger import get_logger

logger = get_logger(__name__)

PENALTY_CAP = 100.0


def penalty(value: float, threshold: float) -> float:
    """Scale a drift value to a 0..100 penalty, where ``threshold`` maps to 100."""
    return min(PENALTY_CAP, max(0.0, value / threshold * PENALTY_CAP))


def effective_weights(weights: HealthWeights, perf_available: bool) -> tuple[float, float, float]:
    """(data, prediction, performance) weights actually used for the score."""
    if perf_available:
        return weights.data, weights.prediction, weights.performance
    total = weights.data + weights.prediction
    return weights.data / total, weights.prediction / total, 0.0


def health_score(
    data_p: float,
    pred_p: float,
    perf_p: float,
    weights: HealthWeights,
    perf_available: bool,
) -> float:
    """Health in 0..100 (higher is better)."""
    w_data, w_pred, w_perf = effective_weights(weights, perf_available)
    raw = 100.0 - (w_data * data_p + w_pred * pred_p + w_perf * perf_p)
    return round(min(100.0, max(0.0, raw)), 2)


def status_for(score: float, critical_below: float, warning_below: float) -> HealthStatus:
    """Map a score to green / yellow / red."""
    if score < critical_below:
        return HealthStatus.CRITICAL
    if score < warning_below:
        return HealthStatus.WARNING
    return HealthStatus.HEALTHY


@dataclass(frozen=True)
class AlertCandidate:
    """An alert that the rules say should exist (before the de-duplication check)."""

    model_version_id: int
    dedupe_key: str
    severity: str
    title: str
    detail: dict[str, Any] = field(default_factory=dict)


def build_alert_candidates(
    *,
    model_version_id: int,
    score: float,
    feature_psi: dict[str, float | None],
    perf_drop: float | None,
    unseen_shares: dict[str, float],
    critical_below: float,
    psi_critical: float,
    perf_critical: float,
    unseen_warning: float,
) -> list[AlertCandidate]:
    """Apply the M8 alert rules and return the alerts that fire."""
    candidates: list[AlertCandidate] = []
    mv = model_version_id
    if score < critical_below:
        candidates.append(
            AlertCandidate(
                model_version_id=mv,
                dedupe_key=f"{mv}:health",
                severity=AlertSeverity.CRITICAL.value,
                title=f"Model health is critical ({score:.1f}/100)",
                detail={
                    "current": score,
                    "threshold": critical_below,
                    "suggested_action": "Retrain recommended",
                },
            )
        )
    for feature, value in feature_psi.items():
        if value is not None and value > psi_critical:
            candidates.append(
                AlertCandidate(
                    model_version_id=mv,
                    dedupe_key=f"{mv}:psi:{feature}",
                    severity=AlertSeverity.WARNING.value,
                    title=f"Feature '{feature}' drifted (PSI {value:.3f})",
                    detail={
                        "feature": feature,
                        "current": round(value, 6),
                        "threshold": psi_critical,
                        "suggested_action": "Retrain recommended",
                    },
                )
            )
    if perf_drop is not None and perf_drop > perf_critical:
        candidates.append(
            AlertCandidate(
                model_version_id=mv,
                dedupe_key=f"{mv}:performance",
                severity=AlertSeverity.CRITICAL.value,
                title=f"Model performance dropped by {perf_drop:.3f}",
                detail={
                    "current": round(perf_drop, 6),
                    "threshold": perf_critical,
                    "suggested_action": "Retrain recommended",
                },
            )
        )
    for category, share in unseen_shares.items():
        if share > unseen_warning:
            candidates.append(
                AlertCandidate(
                    model_version_id=mv,
                    dedupe_key=f"{mv}:unseen:{category}",
                    severity=AlertSeverity.WARNING.value,
                    title=f"'{category}' has {share:.1%} unseen categories",
                    detail={
                        "feature": category,
                        "current": round(share, 6),
                        "threshold": unseen_warning,
                        "suggested_action": "Check upstream data or retrain",
                    },
                )
            )
    return candidates


def is_within_window(created_at: datetime, now: datetime, window: timedelta) -> bool:
    """True when ``created_at`` is inside the de-duplication window."""
    return now - created_at <= window


def persist_alerts(
    db: Session,
    candidates: list[AlertCandidate],
    *,
    dedupe_window_hours: int,
    now: datetime | None = None,
) -> list[Alert]:
    """Store alerts unless the same alert (same dedupe key) fired inside the window."""
    now = now or datetime.now(UTC)
    window = timedelta(hours=dedupe_window_hours)
    created: list[Alert] = []
    for candidate in candidates:
        last = db.scalar(
            select(Alert.created_at)
            .where(Alert.dedupe_key == candidate.dedupe_key)
            .order_by(Alert.created_at.desc())
            .limit(1)
        )
        if last is not None and is_within_window(last, now, window):
            continue
        alert = Alert(
            model_version=candidate.model_version_id,
            severity=candidate.severity,
            title=candidate.title,
            detail_json=candidate.detail,
            dedupe_key=candidate.dedupe_key,
            created_at=now,
        )
        db.add(alert)
        created.append(alert)
    db.flush()
    logger.info(
        "Alerts evaluated", extra={"candidates": len(candidates), "created_alerts": len(created)}
    )
    return created
