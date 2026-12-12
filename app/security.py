"""API key protection.

* ``RECALIBRA_API_KEY`` empty or unset: every route is open (local development).
* ``RECALIBRA_API_KEY`` set: every protected route needs the header ``X-API-Key: <key>``.
  ``/healthz`` stays open so cloud load balancers can health-check the service.
"""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, status

from app.config import get_settings

API_KEY_HEADER = "X-API-Key"


def require_api_key(x_api_key: str | None = Header(default=None, alias=API_KEY_HEADER)) -> None:
    """FastAPI dependency. Raises 401 when a key is configured and the header is wrong."""
    expected = get_settings().api_key_value()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(
        x_api_key.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
