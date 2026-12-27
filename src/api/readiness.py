"""Read-only readiness probe for configuration and Qdrant."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

from qdrant_client import models
from qdrant_client.http.exceptions import UnexpectedResponse

from src.api.errors import ReadinessError
from src.config import secret_value
from src.vectorstore import DENSE_VECTOR, SPARSE_VECTOR, create_qdrant_client

logger = logging.getLogger(__name__)


def _checks(
    *,
    configuration: str = "ok",
    qdrant: str = "ok",
    collection: str = "ok",
) -> dict[str, str]:
    return {
        "configuration": configuration,
        "qdrant": qdrant,
        "collection": collection,
    }


def _sparse_modifier_ok(modifier: object) -> bool:
    if modifier == models.Modifier.IDF:
        return True
    value = getattr(modifier, "value", modifier)
    return str(value).casefold() == "idf"


def _verify_configuration(settings: Any) -> None:
    missing: list[str] = []
    if not getattr(settings, "qdrant_url", None):
        missing.append("QDRANT_URL")
    if not str(getattr(settings, "qdrant_collection", "") or "").strip():
        missing.append("QDRANT_COLLECTION")
    if secret_value(getattr(settings, "groq_api_key", None)) is None:
        missing.append("GROQ_API_KEY")
    if not str(getattr(settings, "hf_embedding_model", "") or "").strip():
        missing.append("HF_EMBEDDING_MODEL")
    if missing:
        logger.warning(
            "Readiness configuration is missing: %s", ", ".join(missing)
        )
        raise ReadinessError(
            "configuration_error",
            "Required service configuration is incomplete.",
            _checks(configuration="failed", qdrant="skipped", collection="skipped"),
        )


def _verify_collection(client: Any, settings: Any) -> None:
    collection = str(getattr(settings, "qdrant_collection", "") or "").strip()
    if not collection:
        raise ReadinessError(
            "configuration_error",
            "QDRANT_COLLECTION is not configured.",
            _checks(configuration="failed", qdrant="skipped", collection="skipped"),
        )

    try:
        info = client.get_collection(collection)
    except UnexpectedResponse as exc:
        if getattr(exc, "status_code", None) == 404:
            raise ReadinessError(
                "collection_missing",
                f"Qdrant collection '{collection}' does not exist.",
                _checks(configuration="ok", qdrant="ok", collection="missing"),
            ) from exc
        raise

    params = getattr(getattr(info, "config", None), "params", None)
    vectors = getattr(params, "vectors", None)
    if not isinstance(vectors, dict) or DENSE_VECTOR not in vectors:
        raise ReadinessError(
            "collection_misconfigured",
            f"Qdrant collection '{collection}' has no '{DENSE_VECTOR}' vector.",
            _checks(configuration="ok", qdrant="ok", collection="misconfigured"),
        )

    dense = vectors[DENSE_VECTOR]
    expected_size = int(getattr(settings, "hf_embedding_dim", 0) or 0)
    actual_size = int(getattr(dense, "size", 0) or 0)
    if actual_size != expected_size:
        raise ReadinessError(
            "collection_misconfigured",
            f"Qdrant collection '{collection}' uses {actual_size}-dim dense "
            f"vectors, but {expected_size} dimensions are configured.",
            _checks(configuration="ok", qdrant="ok", collection="misconfigured"),
        )

    distance = getattr(dense, "distance", None)
    if str(distance).casefold() != "cosine":
        raise ReadinessError(
            "collection_misconfigured",
            f"Qdrant collection '{collection}' does not use cosine distance.",
            _checks(configuration="ok", qdrant="ok", collection="misconfigured"),
        )

    sparse_vectors = getattr(params, "sparse_vectors", None) or {}
    sparse = sparse_vectors.get(SPARSE_VECTOR)
    if sparse is None:
        raise ReadinessError(
            "collection_misconfigured",
            f"Qdrant collection '{collection}' has no '{SPARSE_VECTOR}' vector.",
            _checks(configuration="ok", qdrant="ok", collection="misconfigured"),
        )
    if not _sparse_modifier_ok(getattr(sparse, "modifier", None)):
        raise ReadinessError(
            "collection_misconfigured",
            f"Qdrant collection '{collection}' does not use IDF sparse vectors.",
            _checks(configuration="ok", qdrant="ok", collection="misconfigured"),
        )


def probe_readiness(
    settings: Any,
    *,
    client_factory: Callable[[Any], Any] | None = None,
) -> Mapping[str, str]:
    """Verify configuration and collection metadata without inference calls."""
    _verify_configuration(settings)

    if client_factory is not None:
        client = client_factory(settings)
    else:
        timeout = float(getattr(settings, "api_readiness_timeout_seconds", 5.0))
        client = create_qdrant_client(settings, timeout=timeout)

    try:
        _verify_collection(client, settings)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()

    return _checks()
