"""Small helpers around the Qdrant collection used for hybrid search."""

from __future__ import annotations

import logging

from qdrant_client import QdrantClient, models

from src.config import Settings, secret_value

logger = logging.getLogger(__name__)

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"

_PAYLOAD_INDEXES = ("law_name_ar", "article_number", "source_file")


def create_qdrant_client(
    settings: Settings,
    *,
    timeout: float = 60.0,
) -> QdrantClient:
    if not settings.qdrant_url:
        raise RuntimeError(
            "QDRANT_URL is not configured. Add your Qdrant Cloud URL to .env."
        )
    try:
        return QdrantClient(
            url=settings.qdrant_url,
            api_key=secret_value(settings.qdrant_api_key),
            timeout=timeout,
        )
    except Exception as exc:  # pragma: no cover - configuration error path
        raise RuntimeError("Unable to initialize the Qdrant client.") from exc


def _dense_size(info: models.CollectionInfo) -> int:
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        dense = vectors.get(DENSE_VECTOR)
        if dense is None:
            raise RuntimeError(
                f"Collection has no '{DENSE_VECTOR}' vector. Use --recreate."
            )
        return dense.size
    return vectors.size


def ensure_collection(
    client: QdrantClient,
    settings: Settings,
    *,
    recreate: bool = False,
) -> None:
    """Create the hybrid collection and payload indexes when needed."""
    name = settings.qdrant_collection
    if client.collection_exists(name):
        if recreate:
            logger.warning("Deleting existing Qdrant collection '%s'.", name)
            client.delete_collection(name)
        else:
            info = client.get_collection(name)
            actual_size = _dense_size(info)
            if actual_size != settings.hf_embedding_dim:
                raise RuntimeError(
                    f"Collection '{name}' uses {actual_size}-dim dense vectors, "
                    f"but HF_EMBEDDING_DIM is {settings.hf_embedding_dim}. "
                    "Use --recreate after changing embedding models."
                )
            return

    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE_VECTOR: models.VectorParams(
                size=settings.hf_embedding_dim,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
        on_disk_payload=True,
    )
    for field in _PAYLOAD_INDEXES:
        client.create_payload_index(
            collection_name=name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )
    logger.info("Created Qdrant collection '%s'.", name)
