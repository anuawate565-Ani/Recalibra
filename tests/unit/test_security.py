"""Unit tests for API-key protection and CORS settings (no database needed)."""

from __future__ import annotations

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from app.security import require_api_key

DB_URL = "postgresql+psycopg://u:p@db.example.com:5432/postgres?sslmode=require"


def _app() -> FastAPI:
    app = FastAPI()

    @app.get("/protected", dependencies=[Depends(require_api_key)])
    def protected() -> dict[str, str]:
        return {"ok": "yes"}

    @app.get("/open")
    def open_route() -> dict[str, str]:
        return {"ok": "open"}

    return app


def _set_key(monkeypatch, key: str) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("RECALIBRA_API_KEY", key)
    from app.config import get_settings

    get_settings.cache_clear()


def test_no_key_configured_means_open_access(monkeypatch) -> None:
    _set_key(monkeypatch, "")
    client = TestClient(_app())
    assert client.get("/protected").status_code == 200


def test_key_configured_rejects_missing_and_wrong_keys(monkeypatch) -> None:
    _set_key(monkeypatch, "s3cret-value")
    client = TestClient(_app())
    assert client.get("/protected").status_code == 401
    wrong = client.get("/protected", headers={"X-API-Key": "nope"})
    assert wrong.status_code == 401
    assert wrong.headers["www-authenticate"] == "ApiKey"


def test_correct_key_is_accepted(monkeypatch) -> None:
    _set_key(monkeypatch, "s3cret-value")
    client = TestClient(_app())
    response = client.get("/protected", headers={"X-API-Key": "s3cret-value"})
    assert response.status_code == 200


def test_unprotected_routes_stay_open_even_with_key(monkeypatch) -> None:
    _set_key(monkeypatch, "s3cret-value")
    assert TestClient(_app()).get("/open").status_code == 200


def test_whitespace_only_key_counts_as_disabled() -> None:
    settings = Settings(_env_file=None, database_url=DB_URL, recalibra_api_key="   ")
    assert settings.api_key_value() == ""


def test_cors_origins_are_parsed_from_comma_list() -> None:
    settings = Settings(
        _env_file=None,
        database_url=DB_URL,
        cors_origins=" https://ui.example.com , http://localhost:8501,, ",
    )
    assert settings.cors_origin_list == ["https://ui.example.com", "http://localhost:8501"]


@pytest.mark.parametrize("raw", ["", "  "])
def test_empty_cors_origins_gives_empty_list(raw: str) -> None:
    settings = Settings(_env_file=None, database_url=DB_URL, cors_origins=raw)
    assert settings.cors_origin_list == []
