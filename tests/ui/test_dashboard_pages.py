"""Renders every Streamlit page with AppTest against a live API (skipped if it is down).

Start the API first:  uvicorn app.main:app --port 8000
A dataset with a trained champion makes the screens richer, but the pages must render
without exceptions even when the database is empty.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
API = "http://127.0.0.1:8000"
PAGES = [
    "ui/pages/overview.py",
    "ui/pages/experiments.py",
    "ui/pages/model_detail.py",
    "ui/pages/live_monitor.py",
    "ui/pages/alerts_retrain.py",
    "ui/pages/explain.py",
    "ui/pages/simulator.py",
]


@pytest.fixture(scope="module", autouse=True)
def api_running() -> None:
    try:
        httpx.get(f"{API}/healthz", timeout=3).raise_for_status()
    except httpx.HTTPError:
        pytest.skip("API not running on 127.0.0.1:8000")


@pytest.fixture(autouse=True)
def _project_on_path(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.chdir(ROOT)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exceptions(page: str) -> None:
    at = AppTest.from_file(str(ROOT / page), default_timeout=90)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_navigation_shell_renders() -> None:
    at = AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
