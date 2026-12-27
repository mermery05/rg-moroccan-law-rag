"""Lazy, thread-safe wiring for API services."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from typing import Any

from src.api.errors import ConfigurationError
from src.api.readiness import probe_readiness
from src.config import get_settings
from src.rag.graph import MoroccanLawRAG


class RAGRuntime:
    """Create expensive services only when the first request needs them.

    The app factory accepts already-built services so tests can run without
    settings, embeddings, Qdrant, or Groq.
    """

    def __init__(
        self,
        *,
        settings: Any | None = None,
        rag_service: Any | None = None,
        qdrant_client_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._rag = rag_service
        self._qdrant_client_factory = qdrant_client_factory
        self._lock = threading.Lock()

    @property
    def settings(self) -> Any:
        if self._settings is None:
            with self._lock:
                if self._settings is None:
                    try:
                        self._settings = get_settings()
                    except Exception as exc:
                        raise ConfigurationError(
                            "Application settings are missing or invalid."
                        ) from exc
        return self._settings

    @property
    def rag(self) -> Any:
        if self._rag is None:
            with self._lock:
                if self._rag is None:
                    try:
                        self._rag = MoroccanLawRAG(
                            self.settings,
                            raise_llm_errors=True,
                        )
                    except ConfigurationError:
                        raise
                    except RuntimeError as exc:
                        raise ConfigurationError(
                            "The RAG service is not configured."
                        ) from exc
        return self._rag

    def check_readiness(self) -> Mapping[str, str]:
        return probe_readiness(
            self.settings,
            client_factory=self._qdrant_client_factory,
        )
