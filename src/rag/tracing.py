"""Optional Langfuse tracing with a zero-cost no-op fallback."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any, TypeVar

from src.config import get_settings, secret_value

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

_settings = get_settings()
_PUBLIC_KEY = secret_value(_settings.langfuse_public_key)
_SECRET_KEY = secret_value(_settings.langfuse_secret_key)
TRACING_ENABLED = bool(_PUBLIC_KEY and _SECRET_KEY)

if TRACING_ENABLED:
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", _PUBLIC_KEY or "")
    os.environ.setdefault("LANGFUSE_SECRET_KEY", _SECRET_KEY or "")
    os.environ.setdefault("LANGFUSE_HOST", _settings.langfuse_host)
    os.environ.setdefault("LANGFUSE_BASE_URL", _settings.langfuse_host)
    from langfuse import observe as _langfuse_observe

    logger.info("Langfuse tracing is enabled.")
else:
    _langfuse_observe = None


def observe(func: F | None = None, /, **kwargs: Any) -> F | Callable[[F], F]:
    """Use Langfuse's decorator when configured, otherwise return the function."""
    if _langfuse_observe is None:
        if func is not None:
            return func
        return lambda inner: inner
    if func is not None:
        return _langfuse_observe(func, **kwargs)
    return _langfuse_observe(**kwargs)


def _client() -> Any | None:
    if not TRACING_ENABLED:
        return None
    from langfuse import get_client

    return get_client()


def update_span(
    *,
    input: Any | None = None,
    output: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    client = _client()
    if client is None:
        return
    try:
        client.update_current_span(input=input, output=output, metadata=metadata)
    except Exception:  # pragma: no cover - observability must never break requests
        logger.debug("Unable to update the current Langfuse span.", exc_info=True)


def update_generation(
    *,
    model: str,
    input: Any,
    output: Any,
    model_parameters: dict[str, Any] | None = None,
    usage_details: dict[str, int] | None = None,
) -> None:
    client = _client()
    if client is None:
        return
    try:
        client.update_current_generation(
            model=model,
            input=input,
            output=output,
            model_parameters=model_parameters,
            usage_details=usage_details,
        )
    except Exception:  # pragma: no cover - observability must never break requests
        logger.debug("Unable to update the current Langfuse generation.", exc_info=True)


def flush_tracing() -> None:
    client = _client()
    if client is not None:
        client.flush()
