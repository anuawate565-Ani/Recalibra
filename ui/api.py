"""Thin HTTP client for the Recalibra API. Every dashboard page talks to the API only."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

TIMEOUT = httpx.Timeout(120.0, connect=5.0)
DEFAULT_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
DEFAULT_API_KEY = os.getenv("RECALIBRA_API_KEY", "")


def base_url() -> str:
    """API base URL: sidebar override first, then the API_BASE_URL environment variable."""
    override = st.session_state.get("api_base_url_override")
    return (override or DEFAULT_BASE_URL).rstrip("/")


def api_key() -> str:
    """API key: sidebar override first, then RECALIBRA_API_KEY. Empty means no key."""
    override = st.session_state.get("api_key_override")
    return (override if override is not None else DEFAULT_API_KEY).strip()


def _headers() -> dict[str, str]:
    key = api_key()
    return {"X-API-Key": key} if key else {}


class ApiError(RuntimeError):
    """The API answered with an error status. ``str(error)`` is the API's detail."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _handle(response: httpx.Response) -> Any:
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(response.status_code, str(detail))
    return response.json()


def _clean(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if v is not None}


def get(path: str, **params: Any) -> Any:
    """GET without caching."""
    with httpx.Client(base_url=base_url(), timeout=TIMEOUT, headers=_headers()) as client:
        return _handle(client.get(path, params=_clean(params)))


def post(path: str, json: Any = None, files: Any = None, data: Any = None) -> Any:
    """POST JSON or multipart form data."""
    with httpx.Client(base_url=base_url(), timeout=TIMEOUT, headers=_headers()) as client:
        return _handle(client.post(path, json=json, files=files, data=data))


@st.cache_data(ttl=4, show_spinner=False)
def _cached(base: str, key: str, path: str, params: tuple[tuple[str, Any], ...]) -> Any:
    return get(path, **dict(params))


def cget(path: str, **params: Any) -> Any:
    """GET with a 4-second cache. The cache key includes URL and key, so switching
    servers in the sidebar never shows stale data from the old one."""
    return _cached(base_url(), api_key(), path, tuple(sorted(_clean(params).items())))


def refresh() -> None:
    """Forget cached reads (call after any write)."""
    _cached.clear()


def safe(call: Any, *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
    """Run a call and return ``(value, error_message)`` instead of raising."""
    try:
        return call(*args, **kwargs), None
    except ApiError as exc:
        return None, exc.detail
    except httpx.HTTPError as exc:
        return None, f"API unreachable at {base_url()}: {exc.__class__.__name__}"
