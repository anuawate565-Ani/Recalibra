"""Central logging setup for Recalibra.

* ``console`` format: human readable, for local development.
* ``json`` format: one JSON object per line, for Docker / log aggregation.

Usage::

    from app.utils.logger import configure_logging, get_logger

    configure_logging("INFO", "console")   # once, at process start
    logger = get_logger(__name__)
    logger.info("model trained", extra={"algo": "xgboost", "cv_mean": 0.91})
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

_HANDLER_MARKER = "_recalibra_handler"
_CONSOLE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# Attributes present on every LogRecord; anything else came from ``extra=...``.
_STANDARD_RECORD_ATTRS: frozenset[str] = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__
) | {"message", "asctime", "taskName"}

# Third-party loggers that are too chatty at INFO/DEBUG.
_NOISY_LOGGERS: tuple[str, ...] = (
    "urllib3",
    "httpx",
    "httpcore",
    "matplotlib",
    "PIL",
    "numba",
    "apscheduler",
    "alembic",
)


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON documents."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize ``record`` (including ``extra`` fields and tracebacks) to JSON."""
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extras = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_")
        }
        if extras:
            payload["extra"] = extras
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: str = "INFO", fmt: str = "console") -> None:
    """Configure the root logger. Safe to call repeatedly (it replaces its own handler).

    Args:
        level: Standard level name (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        fmt: ``"console"`` or ``"json"``.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stdout)
    setattr(handler, _HANDLER_MARKER, True)
    handler.setFormatter(JsonFormatter() if fmt == "json" else logging.Formatter(_CONSOLE_FORMAT))
    root.addHandler(handler)
    root.setLevel(level.upper())

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def _is_configured() -> bool:
    return any(getattr(h, _HANDLER_MARKER, False) for h in logging.getLogger().handlers)


def get_logger(name: str) -> logging.Logger:
    """Return a logger; applies sensible defaults if logging was not configured yet."""
    if not _is_configured():
        configure_logging()
    return logging.getLogger(name)
