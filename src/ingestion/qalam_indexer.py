"""Embed and index final Qalam chunks into a versioned Qdrant collection.

All chunks are embedded and uploaded; there is no length, article-number,
similarity, or provision-scope filtering. Point IDs are the deterministic
chunk UUIDs, so re-indexing is repeatable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from qdrant_client import QdrantClient, models

from src.config import Settings
from src.embeddings import (
    DenseEmbedder,
    SparseEmbedder,
    resolve_model_revision,
)
from src.ingestion.recursive_legal_chunker import LegalChunk
from src.vectorstore import (
    DENSE_VECTOR,
    SPARSE_VECTOR,
    create_qdrant_client,
    ensure_collection,
)

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"
INGESTION_MANIFEST_NAME = "ingestion_manifest.json"
OLD_AZURE_COLLECTION = "moroccan_law"
_QALAM_COLLECTION_PREFIX = "moroccan_law_qalam_"


class IndexingError(RuntimeError):
    """Raised when final Qalam chunks cannot be embedded or indexed safely."""


@dataclass(frozen=True, slots=True)
class QalamCorpusProvenance:
    extraction_method: str
    extraction_version: str
    qalam_version: str
    chunker_version: str
    profile_version: str
    profiles_by_source: dict[str, dict[str, str]]

    def fields_for(self, source_file: str) -> dict[str, object]:
        profile = self.profiles_by_source.get(source_file, {})
        return {
            "extraction_method": self.extraction_method,
            "extraction_version": self.extraction_version,
            "qalam_version": self.qalam_version,
            "chunker_version": self.chunker_version,
            "profile_version": self.profile_version,
            "profile_content_hash": profile.get("profile_content_hash"),
        }


@dataclass(frozen=True, slots=True)
class IndexResult:
    collection: str
    total_chunks: int
    embedded: int
    indexed: int
    model: str
    model_revision: str | None
    dimension: int
    point_ids_verified: bool
    payload_text_verified: bool
    dense_dimensions_verified: bool
    batch_size: int
    batches: int
    smoke_queries: list[dict[str, object]] = field(default_factory=list)


def _read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


def load_final_chunks(chunks_dir: Path) -> tuple[list[LegalChunk], dict]:
    """Load and validate every final Qalam chunk plus its pipeline manifest."""
    chunks_dir = chunks_dir.resolve()
    manifest_path = chunks_dir / MANIFEST_NAME
    if not manifest_path.exists():
        raise IndexingError(
            f"Final Qalam manifest not found: {manifest_path}. "
            "Run tools/run_qalam_pipeline.py first."
        )
    manifest = _read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("corpus") != "qalam-only":
        raise IndexingError(f"Invalid Qalam pipeline manifest: {manifest_path}")

    documents = manifest.get("documents")
    if not isinstance(documents, list) or not documents:
        raise IndexingError("Qalam manifest contains no documents.")

    hashes_by_source: dict[str, str] = {}
    for document in documents:
        if not isinstance(document, dict):
            raise IndexingError("Qalam manifest document entry is malformed.")
        source_file = str(document.get("source_file") or "")
        pdf_hash = str(document.get("pdf_sha256") or "")
        if not source_file or len(pdf_hash) != 64:
            raise IndexingError(
                f"Qalam manifest document lacks source/hash: {document!r}"
            )
        if source_file in hashes_by_source:
            raise IndexingError(f"Duplicate source in Qalam manifest: {source_file}")
        hashes_by_source[source_file] = pdf_hash

    chunk_files = sorted(chunks_dir.glob("*.chunks.json"))
    if len(chunk_files) != len(hashes_by_source):
        raise IndexingError(
            f"Expected {len(hashes_by_source)} chunk files, found {len(chunk_files)}."
        )

    chunks: list[LegalChunk] = []
    seen_ids: set[str] = set()
    sources_seen: set[str] = set()
    for path in chunk_files:
        rows = _read_json(path)
        if not isinstance(rows, list) or not rows:
            raise IndexingError(f"Chunk file is empty or malformed: {path}")
        file_source: str | None = None
        for row in rows:
            if not isinstance(row, dict):
                raise IndexingError(f"Chunk row is not an object in {path}")
            try:
                chunk = LegalChunk.model_validate(row)
            except Exception as exc:
                raise IndexingError(f"Invalid chunk in {path}: {exc}") from exc
            if not chunk.text.strip():
                raise IndexingError(f"Empty chunk text: {chunk.chunk_id}")
            expected_hash = hashes_by_source.get(chunk.source_file)
            if expected_hash is None:
                raise IndexingError(
                    f"Chunk source not present in Qalam manifest: {chunk.source_file}"
                )
            if chunk.source_pdf_sha256 != expected_hash:
                raise IndexingError(
                    f"PDF hash mismatch for chunk {chunk.chunk_id}: "
                    f"{chunk.source_pdf_sha256} != {expected_hash}"
                )
            if file_source is None:
                file_source = chunk.source_file
            elif file_source != chunk.source_file:
                raise IndexingError(f"Mixed source files in {path}")
            if chunk.document_id != expected_hash:
                raise IndexingError(
                    f"document_id does not match source PDF hash: {chunk.chunk_id}"
                )
            if chunk.chunk_id in seen_ids:
                raise IndexingError(f"Duplicate final chunk ID: {chunk.chunk_id}")
            seen_ids.add(chunk.chunk_id)
            chunks.append(chunk)
        if file_source is not None:
            if file_source in sources_seen:
                raise IndexingError(f"Duplicate chunk file for source: {file_source}")
            sources_seen.add(file_source)

    missing = set(hashes_by_source) - sources_seen
    if missing:
        raise IndexingError(f"No chunks found for manifest sources: {sorted(missing)}")
    if len(chunks) != int(manifest.get("total_chunks", -1)):
        raise IndexingError(
            f"Chunk count {len(chunks)} does not match manifest total "
            f"{manifest.get('total_chunks')}."
        )
    if len(seen_ids) != len(chunks):
        raise IndexingError("Duplicate chunk IDs detected after loading.")

    logger.info(
        "Loaded %s final Qalam chunks from %s documents",
        len(chunks),
        len(sources_seen),
    )
    return chunks, manifest


def _point_id(chunk_id: str) -> str:
    try:
        return str(uuid.UUID(chunk_id))
    except (ValueError, AttributeError) as exc:
        raise IndexingError(f"Chunk ID is not a valid UUID: {chunk_id!r}") from exc


def _corpus_provenance(manifest: dict) -> QalamCorpusProvenance:
    profiles: dict[str, dict[str, str]] = {}
    for document in manifest.get("documents", []):
        source_file = str(document.get("source_file") or "")
        if source_file:
            profiles[source_file] = {
                "profile_content_hash": str(
                    document.get("profile_content_hash") or ""
                )
            }
    return QalamCorpusProvenance(
        extraction_method=str(manifest.get("extraction_method") or ""),
        extraction_version=str(manifest.get("extraction_version") or ""),
        qalam_version=str(manifest.get("qalam_version") or ""),
        chunker_version=str(manifest.get("chunker_version") or ""),
        profile_version=str(manifest.get("profile_version") or ""),
        profiles_by_source=profiles,
    )


def _payload(
    chunk: LegalChunk,
    provenance: QalamCorpusProvenance,
) -> dict[str, object]:
    payload = chunk.model_dump(mode="json")
    payload.update(provenance.fields_for(chunk.source_file))
    # Keep the full legal text and every provenance field untouched.
    if payload.get("chunk_id") != chunk.chunk_id or payload.get("text") != chunk.text:
        raise IndexingError(f"Payload serialization changed chunk {chunk.chunk_id}.")
    if payload.get("extraction_method") != "qalam-native":
        raise IndexingError(
            f"Missing Qalam extraction provenance for chunk {chunk.chunk_id}."
        )
    return payload


def _scroll_payloads(
    client: QdrantClient,
    collection: str,
) -> list[models.Record]:
    records: list[models.Record] = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        records.extend(batch)
        if offset is None:
            break
    return records


def _existing_chunk_ids(client: QdrantClient, collection: str) -> set[str] | None:
    if not client.collection_exists(collection):
        return None
    ids: set[str] = set()
    for record in _scroll_payloads(client, collection):
        payload = record.payload or {}
        chunk_id = payload.get("chunk_id")
        if chunk_id:
            ids.add(str(chunk_id))
        else:
            ids.add(str(record.id))
    return ids


def _run_batch_with_retries(
    operation: Callable[[], None],
    *,
    batch_number: int,
    batch_total: int,
    retries: int,
) -> None:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            operation()
            return
        except Exception as exc:  # pragma: no cover - depends on Qdrant/ONNX runtime
            last_error = exc
            logger.warning(
                "Batch %s/%s attempt %s/%s failed: %s",
                batch_number,
                batch_total,
                attempt,
                retries,
                exc,
            )
            if attempt < retries:
                time.sleep(min(2 * attempt, 10))
    raise IndexingError(
        f"Batch {batch_number}/{batch_total} failed after {retries} attempts: "
        f"{last_error}"
    ) from last_error


def _verify_dense_dimensions(
    client: QdrantClient,
    collection: str,
    chunk_ids: list[str],
    expected_dimension: int,
) -> bool:
    sample = [_point_id(chunk_id) for chunk_id in chunk_ids[: min(10, len(chunk_ids))]]
    points = client.retrieve(
        collection_name=collection,
        ids=sample,
        with_payload=False,
        with_vectors=[DENSE_VECTOR],
    )
    if len(points) != len(sample):
        raise IndexingError(
            f"Dense-dimension sample expected {len(sample)} points, got {len(points)}."
        )
    for point in points:
        vectors = point.vector
        dense = vectors.get(DENSE_VECTOR) if isinstance(vectors, dict) else vectors
        if dense is None or len(dense) != expected_dimension:
            actual = None if dense is None else len(dense)
            raise IndexingError(
                f"Point {point.id} has dense dimension {actual}, "
                f"expected {expected_dimension}."
            )
    return True


def index_qalam_chunks(
    settings: Settings,
    chunks_dir: Path,
    *,
    client: QdrantClient | None = None,
    recreate: bool = False,
    batch_size: int | None = None,
    retries: int = 3,
) -> IndexResult:
    """Embed and upsert every final Qalam chunk into the configured collection."""
    chunks, pipeline_manifest = load_final_chunks(chunks_dir)
    provenance = _corpus_provenance(pipeline_manifest)
    collection = settings.qdrant_collection
    if recreate and not collection.startswith(_QALAM_COLLECTION_PREFIX):
        raise IndexingError(
            f"Refusing to recreate non-Qalam collection '{collection}'. "
            "Use a versioned moroccan_law_qalam_* collection."
        )

    qdrant = client or create_qdrant_client(settings)
    expected_ids = {chunk.chunk_id for chunk in chunks}
    existing_ids = _existing_chunk_ids(qdrant, collection)
    if existing_ids is not None:
        if recreate:
            logger.warning("Recreating target collection '%s'.", collection)
            qdrant.delete_collection(collection)
            existing_ids = None
        elif existing_ids and existing_ids != expected_ids:
            raise IndexingError(
                f"Collection '{collection}' already contains {len(existing_ids)} "
                "points whose chunk IDs differ from the final corpus. "
                "Rerun with --recreate to rebuild only this Qalam collection."
            )

    ensure_collection(qdrant, settings)

    dense = DenseEmbedder(settings)
    sparse = SparseEmbedder(settings)
    resolved_batch_size = batch_size or settings.index_batch_size
    if resolved_batch_size < 1:
        raise IndexingError("Batch size must be positive.")

    total = len(chunks)
    batches = (total + resolved_batch_size - 1) // resolved_batch_size
    embedded = 0
    indexed = 0

    logger.info(
        "Embedding/indexing %s chunks into '%s' in %s batches of %s",
        total,
        collection,
        batches,
        resolved_batch_size,
    )
    for start in range(0, total, resolved_batch_size):
        batch_number = start // resolved_batch_size + 1
        batch = chunks[start : start + resolved_batch_size]
        texts = [chunk.text for chunk in batch]
        point_ids = [_point_id(chunk.chunk_id) for chunk in batch]

        dense_vectors: list[list[float]] = []
        sparse_vectors: list[models.SparseVector] = []

        def embed_and_upsert() -> None:
            nonlocal embedded, indexed
            vectors = dense.embed_documents(texts)
            if len(vectors) != len(batch):
                raise IndexingError(
                    f"Dense embedder returned {len(vectors)} vectors for "
                    f"{len(batch)} chunks."
                )
            sparse_values = sparse.embed_documents(texts)
            if len(sparse_values) != len(batch):
                raise IndexingError(
                    f"Sparse embedder returned {len(sparse_values)} vectors for "
                    f"{len(batch)} chunks."
                )
            points = [
                models.PointStruct(
                    id=point_id,
                    vector={
                        DENSE_VECTOR: dense_vector,
                        SPARSE_VECTOR: sparse_vector,
                    },
                    payload=_payload(chunk, provenance),
                )
                for chunk, point_id, dense_vector, sparse_vector in zip(
                    batch, point_ids, vectors, sparse_values, strict=True
                )
            ]
            qdrant.upsert(
                collection_name=collection,
                points=points,
                wait=True,
            )
            embedded += len(batch)
            indexed += len(batch)

        _run_batch_with_retries(
            embed_and_upsert,
            batch_number=batch_number,
            batch_total=batches,
            retries=retries,
        )
        logger.info(
            "Batch %s/%s indexed: %s/%s chunks",
            batch_number,
            batches,
            indexed,
            total,
        )

    if embedded != total or indexed != total:
        raise IndexingError(
            f"Embedded/indexed counts {embedded}/{indexed} do not match {total}."
        )

    actual_count = qdrant.count(collection_name=collection, exact=True).count
    if actual_count != total:
        raise IndexingError(
            f"Qdrant collection '{collection}' contains {actual_count} points, "
            f"expected {total}."
        )

    records = _scroll_payloads(qdrant, collection)
    if len(records) != total:
        raise IndexingError(
            f"Scroll returned {len(records)} points, expected {total}."
        )
    required_payload_fields = (
        "chunk_id",
        "text",
        "source_file",
        "source_pdf_sha256",
        "document_id",
        "chunk_method",
        "parent_node_id",
        "provision_scope",
        "page_start",
        "page_end",
        "chunk_part",
        "chunk_total",
        "extraction_method",
        "extraction_version",
        "qalam_version",
        "chunker_version",
        "profile_version",
        "profile_content_hash",
    )
    indexed_ids: set[str] = set()
    payload_text_hashes: dict[str, str] = {}
    for record in records:
        payload = record.payload or {}
        chunk_id = str(payload.get("chunk_id") or "")
        text = payload.get("text")
        if not chunk_id or not isinstance(text, str):
            raise IndexingError(f"Point {record.id} is missing chunk_id/text payload.")
        missing_fields = [
            field for field in required_payload_fields if field not in payload
        ]
        if missing_fields:
            raise IndexingError(
                f"Point {record.id} is missing payload fields: {missing_fields}"
            )
        if payload.get("extraction_method") != "qalam-native":
            raise IndexingError(
                f"Point {record.id} is not marked as Qalam-native."
            )
        indexed_ids.add(chunk_id)
        payload_text_hashes[chunk_id] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if str(record.id) != _point_id(chunk_id):
            raise IndexingError(
                f"Point ID {record.id} is not the stable chunk ID {chunk_id}."
            )

    point_ids_verified = indexed_ids == expected_ids
    payload_text_verified = all(
        payload_text_hashes.get(chunk.chunk_id)
        == hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
        for chunk in chunks
    )
    if not point_ids_verified or not payload_text_verified:
        raise IndexingError(
            "Payload verification failed after indexing "
            f"(ids={point_ids_verified}, text={payload_text_verified})."
        )

    dense_dimensions_verified = _verify_dense_dimensions(
        qdrant,
        collection,
        [chunk.chunk_id for chunk in chunks],
        settings.hf_embedding_dim,
    )

    return IndexResult(
        collection=collection,
        total_chunks=total,
        embedded=embedded,
        indexed=indexed,
        model=settings.hf_embedding_model,
        model_revision=resolve_model_revision(
            settings.hf_embedding_model, settings.cache_dir
        ),
        dimension=settings.hf_embedding_dim,
        point_ids_verified=point_ids_verified,
        payload_text_verified=payload_text_verified,
        dense_dimensions_verified=dense_dimensions_verified,
        batch_size=resolved_batch_size,
        batches=batches,
    )


def build_ingestion_manifest(
    *,
    chunks_dir: Path,
    settings: Settings,
    result: IndexResult,
    smoke_queries: list[dict[str, object]],
    preserved_collection: dict[str, object],
) -> dict[str, object]:
    """Merge the Phase-1 pipeline manifest with embedding/indexing provenance."""
    pipeline = _read_json((chunks_dir.resolve() / MANIFEST_NAME))
    if not isinstance(pipeline, dict):
        raise IndexingError("Pipeline manifest is not an object.")
    payload = {
        **pipeline,
        "embedding": {
            "model": result.model,
            "revision": result.model_revision,
            "dimension": result.dimension,
            "pooling": "mean",
            "normalization": "l2",
            "document_prefix": "passage: ",
            "query_prefix": "query: ",
            "provider": "CPUExecutionProvider",
        },
        "qdrant": {
            "collection": result.collection,
            "dense_vector": DENSE_VECTOR,
            "sparse_vector": SPARSE_VECTOR,
            "dense_distance": "cosine",
            "sparse_modifier": "idf",
            "fusion": "rrf",
        },
        "indexing": {
            "total_chunks": result.total_chunks,
            "embedded": result.embedded,
            "indexed": result.indexed,
            "batch_size": result.batch_size,
            "batches": result.batches,
            "point_ids_verified": result.point_ids_verified,
            "payload_text_verified": result.payload_text_verified,
            "dense_dimensions_verified": result.dense_dimensions_verified,
            "payload_provenance_fields": [
                "extraction_method",
                "extraction_version",
                "qalam_version",
                "chunker_version",
                "profile_version",
                "profile_content_hash",
            ],
        },
        "verification": {
            "smoke_queries": smoke_queries,
        },
        "preserved_collection": preserved_collection,
    }
    return payload
