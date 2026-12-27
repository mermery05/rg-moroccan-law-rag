"""Dense (local Hugging Face ONNX) and sparse BM25 embeddings."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from fastembed.sparse.bm25 import Bm25
from qdrant_client import models

from src.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _CustomDenseModel:
    source: ModelSource
    dimension: int
    model_file: str = "onnx/model.onnx"


# FastEmbed 0.8.1 does not ship this model; register it through the official
# custom-model API before constructing TextEmbedding.
_CUSTOM_DENSE_MODELS: dict[str, _CustomDenseModel] = {
    "intfloat/multilingual-e5-small": _CustomDenseModel(
        source=ModelSource(hf="intfloat/multilingual-e5-small"),
        dimension=384,
    ),
}

_REGISTRATION_LOCK = threading.Lock()


def _ensure_dense_model_registered(model_name: str, dimension: int) -> None:
    """Register a known custom model exactly once, failing on unsafe configs."""
    custom = _CUSTOM_DENSE_MODELS.get(model_name.casefold())
    if custom is None:
        supported = {
            str(entry["model"]).casefold()
            for entry in TextEmbedding.list_supported_models()
        }
        if model_name.casefold() not in supported:
            raise RuntimeError(
                f"Embedding model '{model_name}' is not supported by FastEmbed "
                "and has no registered custom-model definition."
            )
        return

    if dimension != custom.dimension:
        raise RuntimeError(
            f"Embedding model '{model_name}' requires HF_EMBEDDING_DIM="
            f"{custom.dimension}, but {dimension} is configured."
        )

    with _REGISTRATION_LOCK:
        supported = {
            str(entry["model"]).casefold()
            for entry in TextEmbedding.list_supported_models()
        }
        if model_name.casefold() in supported:
            return
        TextEmbedding.add_custom_model(
            model=model_name,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=custom.source,
            dim=custom.dimension,
            model_file=custom.model_file,
        )
        logger.info("Registered FastEmbed custom model '%s'.", model_name)


def resolve_model_revision(model_name: str, cache_dir: Path) -> str | None:
    """Return the cached Hugging Face commit for provenance, when available."""
    safe_name = "models--" + model_name.replace("/", "--")
    snapshots = cache_dir / "fastembed" / safe_name / "snapshots"
    if not snapshots.is_dir():
        return None
    revisions = sorted(path.name for path in snapshots.iterdir() if path.is_dir())
    return revisions[-1] if revisions else None


def _load_stopwords_utf8(
    cls: type[Bm25], model_dir: Path, language: str
) -> list[str]:
    """FastEmbed 0.8.1 reads its UTF-8 stopword files with the Windows ANSI codec."""
    path = Path(model_dir) / f"{language}.txt"
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


# Keep the Arabic stemmer and stopwords instead of disabling the whole path.
Bm25._load_stopwords = classmethod(_load_stopwords_utf8)  # type: ignore[method-assign]


class DenseEmbedder:
    """Multilingual dense embeddings through local FastEmbed ONNX."""

    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.hf_embedding_model
        self._dim = settings.hf_embedding_dim
        self._batch_size = settings.hf_embedding_batch_size
        _ensure_dense_model_registered(self._model_name, self._dim)
        self._model = TextEmbedding(
            model_name=self._model_name,
            cache_dir=str(settings.cache_dir / "fastembed"),
            providers=["CPUExecutionProvider"],
            cuda=False,
        )
        is_e5 = "e5" in self._model_name.casefold()
        self._query_prefix = "query: " if is_e5 else ""
        self._document_prefix = "passage: " if is_e5 else ""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = [
                self._apply_prefix(self._document_prefix, text)
                for text in texts[start : start + self._batch_size]
            ]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch(
            [self._apply_prefix(self._query_prefix, text)]
        )[0]

    @staticmethod
    def _apply_prefix(prefix: str, text: str) -> str:
        """Apply the E5 prefix exactly once, even if the caller supplied one."""
        if not prefix:
            return text
        stripped = text.lstrip()
        for known in ("query: ", "passage: "):
            if stripped.startswith(known):
                return prefix + stripped[len(known) :]
        return prefix + text

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        raw = list(self._model.embed(texts, batch_size=len(texts)))
        vectors = np.asarray(raw, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise RuntimeError(
                f"Embedding model '{self._model_name}' returned an unexpected shape."
            )
        if vectors.shape[1] != self._dim:
            raise RuntimeError(
                f"Embedding model '{self._model_name}' returned {vectors.shape[1]} "
                f"dimensions, but HF_EMBEDDING_DIM is {self._dim}."
            )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
        return vectors.tolist()


class SparseEmbedder:
    """Local BM25 sparse vectors tuned for Arabic legal terms."""

    def __init__(self, settings: Settings) -> None:
        self._model = SparseTextEmbedding(
            model_name="Qdrant/bm25",
            language="arabic",
            cache_dir=str(settings.cache_dir / "fastembed"),
        )

    def embed_documents(self, texts: Sequence[str]) -> list[models.SparseVector]:
        if not texts:
            return []
        return [
            models.SparseVector(
                indices=embedding.indices.tolist(),
                values=embedding.values.tolist(),
            )
            for embedding in self._model.embed(list(texts))
        ]

    def embed_query(self, text: str) -> models.SparseVector:
        return self.embed_documents([text])[0]
