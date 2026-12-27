"""Optional bearer-key authentication for the HTTP API."""

from __future__ import annotations

import secrets

from fastapi import Request

from src.api.errors import APIError, ConfigurationError
from src.config import secret_value


def require_api_key(request: Request) -> None:
    """Require a bearer token only when API_ACCESS_KEY is configured."""
    runtime = request.app.state.runtime
    try:
        settings = runtime.settings
    except ConfigurationError as exc:
        raise APIError(
            503,
            "configuration_error",
            "The API is not configured.",
        ) from exc

    expected = secret_value(getattr(settings, "api_access_key", None))
    if expected is None:
        return

    authorization = request.headers.get("Authorization", "")
    scheme, _, credentials = authorization.partition(" ")
    token = credentials.strip()
    if scheme.casefold() != "bearer" or not token:
        raise APIError(
            401,
            "authentication_required",
            "A bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not secrets.compare_digest(
        token.encode("utf-8"), expected.encode("utf-8")
    ):
        raise APIError(
            401,
            "invalid_token",
            "The bearer token is invalid.",
            headers={"WWW-Authenticate": "Bearer"},
        )
