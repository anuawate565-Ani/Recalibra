"""Unit tests for app/utils/logger.py."""

from __future__ import annotations

import json
import logging

from app.utils.logger import JsonFormatter, configure_logging, get_logger


def test_json_formatter_includes_extra_fields() -> None:
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    record.algo = "xgboost"
    payload = json.loads(JsonFormatter().format(record))
    assert payload["message"] == "hello world"
    assert payload["level"] == "INFO"
    assert payload["extra"] == {"algo": "xgboost"}


def test_json_formatter_includes_exception() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", (), sys.exc_info())
    payload = json.loads(JsonFormatter().format(record))
    assert "ValueError: boom" in payload["exception"]


def test_configure_logging_is_idempotent() -> None:
    root = logging.getLogger()
    configure_logging("INFO", "console")
    configure_logging("DEBUG", "json")
    owned = [h for h in root.handlers if getattr(h, "_recalibra_handler", False)]
    assert len(owned) == 1
    assert isinstance(owned[0].formatter, JsonFormatter)
    assert root.level == logging.DEBUG


def test_get_logger_returns_named_logger() -> None:
    assert get_logger("recalibra.test").name == "recalibra.test"
