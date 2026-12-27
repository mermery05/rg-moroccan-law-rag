"""Offline dense-retrieval comparison: Azure baseline chunks vs Qalam chunks.

This is an evaluation script, not production retrieval. It loads both chunk
collections, embeds them with the existing local E5 implementation, and ranks
chunks in memory. It never connects to Qdrant or writes to the chunk files.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.arabic_text import extract_article_value, normalize_arabic

BASELINE_COLLECTION = "azure_baseline"
QALAM_COLLECTION = "qalam"
COLLECTIONS = (BASELINE_COLLECTION, QALAM_COLLECTION)
DEFAULT_BASELINE_DIR = PROJECT_ROOT / "data" / "chunks"
DEFAULT_QALAM_DIR = PROJECT_ROOT / "data" / "qalam_final_chunks"
DEFAULT_QUERY_FILE = PROJECT_ROOT / "evaluation" / "retrieval_queries.jsonl"
TOP_K = 10
_METRIC_KEYS = ("hit@5", "hit@10", "recall@5", "recall@10", "mrr@5", "mrr@10")

_DOCUMENT_PUNCTUATION = re.compile(r"[^\w\u0600-\u06ff]+", re.UNICODE)
_SPACES = re.compile(r"\s+")
_BIS_SUFFIX = re.compile(r"(?<=[0-9])\s*[-–]?\s*bis\b", re.IGNORECASE)
_FULL_ARTICLE = re.compile(
    r"^(?P<number>[0-9]{1,4}(?:\s*[-–]\s*[0-9]{1,3})?)"
    r"\s*(?:\(?\s*(?P<repeat>(?:ال)?مكرر(?:ة)?)\s*\)?)?$"
)


# ---------------------------------------------------------------------------
# Identifier normalization
# ---------------------------------------------------------------------------


def normalize_article_identifier(value: Any) -> str | None:
    """Return a comparable article key such as ``1`` or ``1 مكرر``.

    Azure chunks store ``المادة 1`` while Qalam stores ``1``. French ``bis``
    and Arabic ``مكرر`` are treated as the same suffix, but a suffixed article
    is never treated as equal to the base article.
    """
    if value is None:
        return None
    text = normalize_arabic(str(value)).strip()
    if not text:
        return None

    text = _BIS_SUFFIX.sub(" مكرر", text)
    extracted = extract_article_value(text)
    if extracted:
        return extracted

    match = _FULL_ARTICLE.fullmatch(text)
    if match:
        number = re.sub(r"\s*[-–]\s*", "-", match.group("number"))
        return f"{number} مكرر" if match.group("repeat") else number

    # A bare Arabic ordinal (for example "الأولى") is accepted too.
    extracted = extract_article_value(f"المادة {text}")
    if extracted:
        return extracted

    return _SPACES.sub(" ", text)


def normalize_provision_scope(value: Any) -> str:
    """Normalize the scope; the Azure chunks do not carry this field."""
    if value is None:
        return "main"
    text = normalize_arabic(str(value)).casefold().strip()
    return text or "main"


def normalize_document_identifier(value: Any) -> str:
    """Normalize a filename, stem, or hash into a comparable document key."""
    if value is None:
        return ""
    text = normalize_arabic(str(value)).casefold().strip().replace("\\", "/")
    name = text.rsplit("/", 1)[-1]
    if name.endswith(".pdf"):
        name = name[:-4]
    name = _DOCUMENT_PUNCTUATION.sub(" ", name)
    return _SPACES.sub(" ", name).strip()


class DocumentRegistry:
    """Resolve shared document identifiers without merging different documents."""

    def __init__(self) -> None:
        self._alias_to_key: dict[str, str] = {}
        self._keys: set[str] = set()

    def register(self, aliases: Iterable[Any], canonical_source: Any) -> str:
        key = normalize_document_identifier(canonical_source)
        if not key:
            raise ValueError("Cannot register a document without a source filename or ID.")

        for alias in aliases:
            normalized = normalize_document_identifier(alias)
            if not normalized:
                continue
            existing = self._alias_to_key.get(normalized)
            if existing is not None and existing != key:
                raise ValueError(
                    f"Document alias {alias!r} maps to both {existing!r} and {key!r}."
                )
            self._alias_to_key[normalized] = key

        self._alias_to_key.setdefault(key, key)
        self._keys.add(key)
        return key

    def resolve(self, identifier: Any) -> str | None:
        return self._alias_to_key.get(normalize_document_identifier(identifier))

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._keys))


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    collection: str
    chunk_id: str
    text: str
    document_key: str
    source_file: str | None
    law_name_ar: str | None
    article_number: str | None
    article_key: str | None
    provision_scope: str
    page_start: int | None
    page_end: int | None
    pages: tuple[int, ...]
    chapter: str | None

    @property
    def provision_key(self) -> tuple[str, str, str] | None:
        if self.article_key is None:
            return None
        return (self.document_key, self.article_key, self.provision_scope)


@dataclass(frozen=True, slots=True)
class ExpectedSource:
    document_key: str
    article_key: str
    provision_scope: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.document_key, self.article_key, self.provision_scope)


@dataclass(frozen=True, slots=True)
class QueryRecord:
    query_id: str
    query: str
    expected: tuple[ExpectedSource, ...]
    raw_expected: tuple[dict[str, Any], ...]
    notes: str | None = None

    @property
    def labeled(self) -> bool:
        return bool(self.expected)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object.")
            rows.append(row)
    return rows


def _load_baseline_rows(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Baseline chunk directory not found: {directory}")
    rows: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(directory.glob("*.jsonl")):
        rows.extend((path, row) for row in _read_jsonl(path))
    if not rows:
        raise ValueError(f"No baseline .jsonl chunks found in {directory}")
    return rows


def _load_qalam_rows(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Qalam chunk directory not found: {directory}")
    rows: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(directory.glob("*.chunks.json")):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, list):
            raise ValueError(f"{path}: expected a JSON array of chunks.")
        for row in payload:
            if not isinstance(row, dict):
                raise ValueError(f"{path}: expected each chunk to be a JSON object.")
            rows.append((path, row))
    if not rows:
        raise ValueError(f"No Qalam .chunks.json files found in {directory}")
    return rows


def _row_aliases(row: dict[str, Any]) -> tuple[list[Any], str | None]:
    source_file = row.get("source_file")
    aliases: list[Any] = [source_file]
    if source_file:
        aliases.append(Path(str(source_file)).stem)
    document_id = row.get("document_id")
    if document_id:
        aliases.append(document_id)
    pdf_sha256 = row.get("source_pdf_sha256")
    if pdf_sha256:
        aliases.append(pdf_sha256)
    canonical = source_file or document_id or pdf_sha256
    return aliases, str(canonical) if canonical else None


def _int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _make_chunk(
    row: dict[str, Any], collection: str, registry: DocumentRegistry
) -> ChunkRecord:
    chunk_id = row.get("chunk_id") or row.get("id")
    if not chunk_id:
        raise ValueError(f"{collection} chunk is missing both 'chunk_id' and 'id'.")

    source_file = row.get("source_file")
    document_id = row.get("document_id") or row.get("source_pdf_sha256")
    document_key = registry.resolve(source_file or document_id)
    if document_key is None:
        raise ValueError(f"Could not resolve document identity for chunk {chunk_id!r}.")

    page_start = _int_or_none(row.get("page_start"))
    page_end = _int_or_none(row.get("page_end"))
    raw_pages = row.get("pages")
    if isinstance(raw_pages, list):
        pages = tuple(int(page) for page in raw_pages if page is not None)
    elif page_start is not None and page_end is not None:
        pages = tuple(range(page_start, page_end + 1))
    else:
        pages = ()

    chapter = row.get("chapter")
    if not chapter:
        hierarchy = row.get("parent_hierarchy")
        if isinstance(hierarchy, list) and hierarchy:
            chapter = str(hierarchy[-1])

    article_number = row.get("article_number")
    return ChunkRecord(
        collection=collection,
        chunk_id=str(chunk_id),
        text=str(row.get("text") or ""),
        document_key=document_key,
        source_file=str(source_file) if source_file else None,
        law_name_ar=row.get("law_name_ar"),
        article_number=str(article_number) if article_number is not None else None,
        article_key=normalize_article_identifier(article_number),
        provision_scope=normalize_provision_scope(row.get("provision_scope")),
        page_start=page_start,
        page_end=page_end,
        pages=pages,
        chapter=str(chapter) if chapter else None,
    )


def load_collections(
    baseline_dir: Path, qalam_dir: Path
) -> tuple[list[ChunkRecord], list[ChunkRecord], DocumentRegistry]:
    """Load both collections and build the shared document alias registry."""
    baseline_rows = _load_baseline_rows(baseline_dir)
    qalam_rows = _load_qalam_rows(qalam_dir)

    registry = DocumentRegistry()
    for _, row in baseline_rows + qalam_rows:
        aliases, canonical = _row_aliases(row)
        if canonical is None:
            raise ValueError("Every chunk must carry a source filename or document ID.")
        registry.register(aliases, canonical)

    baseline_chunks = [
        _make_chunk(row, BASELINE_COLLECTION, registry) for _, row in baseline_rows
    ]
    qalam_chunks = [_make_chunk(row, QALAM_COLLECTION, registry) for _, row in qalam_rows]
    return baseline_chunks, qalam_chunks, registry


def load_queries(path: Path, registry: DocumentRegistry) -> list[QueryRecord]:
    if not path.exists():
        raise FileNotFoundError(f"Query file not found: {path}")
    queries: list[QueryRecord] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object.")

            query_id = str(payload.get("query_id") or "").strip()
            query = str(payload.get("query") or "").strip()
            if not query_id:
                raise ValueError(f"{path}:{line_number}: query_id is required.")
            if query_id in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate query_id {query_id!r}.")
            if not query:
                raise ValueError(f"{path}:{line_number}: query text is required.")
            seen_ids.add(query_id)

            raw_sources = payload.get("expected_sources") or []
            if not isinstance(raw_sources, list):
                raise ValueError(
                    f"{path}:{line_number}: expected_sources must be a list."
                )

            expected: list[ExpectedSource] = []
            raw_expected: list[dict[str, Any]] = []
            for source in raw_sources:
                if not isinstance(source, dict):
                    raise ValueError(
                        f"{path}:{line_number}: each expected source must be an object."
                    )
                document_raw = source.get("document_id")
                article_raw = source.get("article_number")
                if document_raw is None or article_raw is None:
                    raise ValueError(
                        f"{path}:{line_number}: expected sources need "
                        "document_id and article_number."
                    )
                document_key = registry.resolve(document_raw)
                if document_key is None:
                    raise ValueError(
                        f"{path}:{line_number}: unknown document_id {document_raw!r}. "
                        f"Known document keys: {', '.join(registry.keys)}"
                    )
                article_key = normalize_article_identifier(article_raw)
                if article_key is None:
                    raise ValueError(
                        f"{path}:{line_number}: empty article_number {article_raw!r}."
                    )
                scope = normalize_provision_scope(source.get("provision_scope"))
                expected.append(ExpectedSource(document_key, article_key, scope))
                raw_expected.append(dict(source))

            # Repeated expectations for the same provision must not inflate recall.
            deduped: list[ExpectedSource] = []
            seen_sources: set[tuple[str, str, str]] = set()
            for source in expected:
                if source.key in seen_sources:
                    continue
                seen_sources.add(source.key)
                deduped.append(source)

            queries.append(
                QueryRecord(
                    query_id=query_id,
                    query=query,
                    expected=tuple(deduped),
                    raw_expected=tuple(raw_expected),
                    notes=str(payload["notes"]) if payload.get("notes") else None,
                )
            )
    if not queries:
        raise ValueError(f"No queries found in {path}")
    return queries


# ---------------------------------------------------------------------------
# Retrieval and metrics
# ---------------------------------------------------------------------------


def normalize_rows(matrix: Any) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2:
        raise ValueError("Expected a 1-D or 2-D vector array.")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)


def cosine_similarity_matrix(
    query_vectors: Any, document_vectors: Any
) -> np.ndarray:
    queries = normalize_rows(query_vectors)
    documents = normalize_rows(document_vectors)
    if queries.shape[1] != documents.shape[1]:
        raise ValueError(
            f"Embedding dimensions differ: {queries.shape[1]} vs {documents.shape[1]}."
        )
    return queries @ documents.T


def rank_by_cosine(
    query_vector: Any, document_vectors: Any, k: int = TOP_K
) -> list[tuple[int, float]]:
    """Return ``(index, cosine_similarity)`` pairs in descending order."""
    if k <= 0:
        return []
    scores = cosine_similarity_matrix(query_vector, document_vectors)[0]
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(index), float(scores[index])) for index in order]


def dedupe_ranked(
    ranked: Sequence[tuple[float, ChunkRecord]]
) -> list[tuple[float, ChunkRecord]]:
    """Keep only the best-ranked chunk for each legal provision."""
    seen: set[tuple[Any, ...]] = set()
    unique: list[tuple[float, ChunkRecord]] = []
    for score, chunk in ranked:
        marker: tuple[Any, ...]
        if chunk.provision_key is None:
            marker = ("__chunk__", chunk.chunk_id)
        else:
            marker = chunk.provision_key
        if marker in seen:
            continue
        seen.add(marker)
        unique.append((score, chunk))
    return unique


def compute_metrics(
    ranked: Sequence[tuple[float, ChunkRecord]],
    expected_keys: Sequence[tuple[str, str, str]],
    k_values: Sequence[int] = (5, 10),
) -> dict[str, float] | None:
    """Compute query-level Hit, Recall, and MRR after provision deduplication."""
    expected = set(expected_keys)
    if not expected:
        return None

    unique = dedupe_ranked(ranked)
    ranked_keys = [chunk.provision_key for _, chunk in unique]
    metrics: dict[str, float] = {"expected_sources": float(len(expected))}

    for k in k_values:
        found: set[tuple[str, str, str]] = set()
        first_rank: int | None = None
        for rank, key in enumerate(ranked_keys[:k], start=1):
            if key is not None and key in expected:
                if first_rank is None:
                    first_rank = rank
                found.add(key)
        metrics[f"hit@{k}"] = 1.0 if found else 0.0
        metrics[f"recall@{k}"] = len(found) / len(expected)
        metrics[f"mrr@{k}"] = (1.0 / first_rank) if first_rank is not None else 0.0
        metrics[f"unique_relevant@{k}"] = float(len(found))
    return metrics


def aggregate_collection_metrics(
    per_query: Sequence[dict[str, float] | None],
) -> dict[str, float] | None:
    """Average labeled queries only; unlabeled queries are ignored."""
    available = [metrics for metrics in per_query if metrics is not None]
    if not available:
        return None
    aggregate: dict[str, float] = {"labeled_queries": float(len(available))}
    for key in _METRIC_KEYS:
        aggregate[key] = round(
            float(np.mean([metrics[key] for metrics in available])), 4
        )
    return aggregate


def _ranked_chunks(
    query_vector: Any, chunks: Sequence[ChunkRecord], vectors: np.ndarray, k: int = TOP_K
) -> list[tuple[float, ChunkRecord]]:
    return [
        (score, chunks[index])
        for index, score in rank_by_cosine(query_vector, vectors, k)
    ]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _collection_stats(chunks: Sequence[ChunkRecord]) -> dict[str, Any]:
    ids = [chunk.chunk_id for chunk in chunks]
    per_document: dict[str, int] = {}
    for chunk in chunks:
        per_document[chunk.document_key] = per_document.get(chunk.document_key, 0) + 1
    return {
        "chunks": len(chunks),
        "documents": len(per_document),
        "duplicate_chunk_ids": len(ids) - len(set(ids)),
        "null_article_chunks": sum(chunk.article_key is None for chunk in chunks),
        "per_document": dict(sorted(per_document.items())),
    }


def _metadata_compatibility(
    baseline_chunks: Sequence[ChunkRecord], qalam_chunks: Sequence[ChunkRecord]
) -> dict[str, Any]:
    return {
        "baseline": {
            "chunk_id_field": "id",
            "document_identity": "source_file stem (no document_id column)",
            "article_number_format": "Arabic label, e.g. المادة 1",
            "provision_scope": "missing; assumed main",
        },
        "qalam": {
            "chunk_id_field": "chunk_id",
            "document_identity": "source_file plus document_id/source_pdf_sha256",
            "article_number_format": "bare value, e.g. 1; null for non-article leaves",
            "provision_scope": "explicit provision_scope",
        },
        "normalization_applied": {
            "document": "source filename stem; hashes resolved to the same document",
            "article": "المادة 1, 1, and 1 bis/1 مكرر normalized to comparable keys",
            "scope": "missing baseline scope treated as main, never merged across scopes",
        },
        "null_article_chunks": {
            BASELINE_COLLECTION: sum(c.article_key is None for c in baseline_chunks),
            QALAM_COLLECTION: sum(c.article_key is None for c in qalam_chunks),
        },
    }


CSV_FIELDS = (
    "query_id",
    "query",
    "has_expected_sources",
    "expected_sources",
    "collection",
    "rank",
    "similarity",
    "chunk_id",
    "document_key",
    "source_file",
    "law_name_ar",
    "article_number",
    "article_key",
    "provision_scope",
    "page_start",
    "page_end",
    "pages",
    "chapter",
    "relevant",
    "text",
)


def _new_output_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        if explicit.exists():
            raise FileExistsError(
                f"Output directory already exists; refusing to overwrite: {explicit}"
            )
        explicit.mkdir(parents=True, exist_ok=False)
        return explicit

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = PROJECT_ROOT / "evaluation" / "runs" / stamp
    candidate = base
    suffix = 1
    while candidate.exists():
        candidate = Path(f"{base}-{suffix}")
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _text_preview(text: str, limit: int = 180) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[:limit] + "…"


def _format_expected(query: QueryRecord) -> str:
    if not query.expected:
        return "none (unlabeled; excluded from metrics)"
    return "; ".join(
        f"{source.document_key} | article {source.article_key} | {source.provision_scope}"
        for source in query.expected
    )


def _print_query(
    query: QueryRecord,
    display: dict[str, list[tuple[float, ChunkRecord]]],
) -> None:
    status = "labeled" if query.labeled else "unlabeled"
    print(f"\n{query.query_id} [{status}] {query.query}")
    print(f"  Expected: {_format_expected(query)}")
    for rank in range(1, TOP_K + 1):
        entries: list[str] = []
        for collection in COLLECTIONS:
            ranked = display[collection]
            if rank > len(ranked):
                continue
            score, chunk = ranked[rank - 1]
            article = chunk.article_number or "—"
            pages = (
                f"p.{chunk.page_start}"
                if chunk.page_start == chunk.page_end
                else f"p.{chunk.page_start}-{chunk.page_end}"
            )
            marker = ""
            if query.labeled and chunk.provision_key in {
                source.key for source in query.expected
            }:
                marker = " *"
            entries.append(
                f"    {collection:<15} {score:.4f} | {chunk.document_key} | "
                f"{article} | {chunk.provision_scope} | {pages}{marker}\n"
                f"      {_text_preview(chunk.text)}"
            )
        if entries:
            print(f"  #{rank}")
            print("\n".join(entries))


def _print_aggregate(summary: dict[str, Any]) -> None:
    print("\nAggregate metrics (labeled queries only)")
    header = f"{'Collection':<18}{'Hit@5':>8}{'Hit@10':>8}{'Recall@5':>10}{'Recall@10':>11}{'MRR@5':>8}{'MRR@10':>9}"
    print(header)
    print("-" * len(header))
    for collection in COLLECTIONS:
        metrics = summary["metrics"][collection]
        if metrics is None:
            print(f"{collection:<18}{'n/a':>8}")
            continue
        print(
            f"{collection:<18}"
            f"{metrics['hit@5']:>8.4f}"
            f"{metrics['hit@10']:>8.4f}"
            f"{metrics['recall@5']:>10.4f}"
            f"{metrics['recall@10']:>11.4f}"
            f"{metrics['mrr@5']:>8.4f}"
            f"{metrics['mrr@10']:>9.4f}"
        )


def run(args: argparse.Namespace) -> int:
    baseline_chunks, qalam_chunks, registry = load_collections(
        args.baseline_dir, args.qalam_dir
    )
    queries = load_queries(args.queries, registry)

    print("Chunk collections")
    for name, chunks in (
        (BASELINE_COLLECTION, baseline_chunks),
        (QALAM_COLLECTION, qalam_chunks),
    ):
        stats = _collection_stats(chunks)
        print(
            f"  {name:<15} {stats['chunks']:>5} chunks | "
            f"{stats['documents']} documents | "
            f"{stats['null_article_chunks']} null-article chunks | "
            f"{stats['duplicate_chunk_ids']} duplicate IDs"
        )
        for document, count in stats["per_document"].items():
            print(f"    {document}: {count}")
    print(
        f"  queries         {len(queries):>5} | "
        f"{sum(query.labeled for query in queries)} labeled | "
        f"{sum(not query.labeled for query in queries)} unlabeled"
    )

    if args.inspect_only:
        print("\nInspect-only: no embeddings or output files were produced.")
        return 0

    output_dir = _new_output_dir(args.output_dir)

    # Reuse the production embedding implementation and its E5 prefixes.
    from src.config import get_settings
    from src.embeddings import DenseEmbedder

    settings = get_settings()
    embedder = DenseEmbedder(settings)

    print(f"\nEmbedding {len(baseline_chunks)} baseline chunks with {settings.hf_embedding_model}...")
    baseline_vectors = normalize_rows(
        embedder.embed_documents([chunk.text for chunk in baseline_chunks])
    )
    print(f"Embedding {len(qalam_chunks)} Qalam chunks...")
    qalam_vectors = normalize_rows(
        embedder.embed_documents([chunk.text for chunk in qalam_chunks])
    )

    csv_rows: list[dict[str, Any]] = []
    per_query: list[dict[str, Any]] = []
    display: dict[str, dict[str, list[tuple[float, ChunkRecord]]]] = {}
    metrics_by_collection: dict[str, list[dict[str, float] | None]] = {
        collection: [] for collection in COLLECTIONS
    }

    print(f"Embedding {len(queries)} queries and ranking...")
    for query in queries:
        query_vector = embedder.embed_query(query.query)
        expected_keys = {source.key for source in query.expected}
        query_display: dict[str, list[tuple[float, ChunkRecord]]] = {}
        query_metrics: dict[str, dict[str, float] | None] = {}

        for collection, chunks, vectors in (
            (BASELINE_COLLECTION, baseline_chunks, baseline_vectors),
            (QALAM_COLLECTION, qalam_chunks, qalam_vectors),
        ):
            ranked = _ranked_chunks(query_vector, chunks, vectors, TOP_K)
            query_display[collection] = ranked
            metrics = compute_metrics(
                ranked,
                [source.key for source in query.expected],
            )
            query_metrics[collection] = metrics
            metrics_by_collection[collection].append(metrics)

            for rank, (score, chunk) in enumerate(ranked, start=1):
                csv_rows.append(
                    {
                        "query_id": query.query_id,
                        "query": query.query,
                        "has_expected_sources": bool(query.expected),
                        "expected_sources": json.dumps(
                            query.raw_expected, ensure_ascii=False
                        ),
                        "collection": collection,
                        "rank": rank,
                        "similarity": round(score, 6),
                        "chunk_id": chunk.chunk_id,
                        "document_key": chunk.document_key,
                        "source_file": chunk.source_file or "",
                        "law_name_ar": chunk.law_name_ar or "",
                        "article_number": chunk.article_number or "",
                        "article_key": chunk.article_key or "",
                        "provision_scope": chunk.provision_scope,
                        "page_start": chunk.page_start if chunk.page_start is not None else "",
                        "page_end": chunk.page_end if chunk.page_end is not None else "",
                        "pages": ";".join(str(page) for page in chunk.pages),
                        "chapter": chunk.chapter or "",
                        "relevant": bool(
                            chunk.provision_key is not None
                            and chunk.provision_key in expected_keys
                        ),
                        "text": chunk.text,
                    }
                )

        display[query.query_id] = query_display
        per_query.append(
            {
                "query_id": query.query_id,
                "query": query.query,
                "labeled": query.labeled,
                "expected_sources": [
                    {
                        "document_key": source.document_key,
                        "article_key": source.article_key,
                        "provision_scope": source.provision_scope,
                    }
                    for source in query.expected
                ],
                "metrics": query_metrics,
            }
        )

    aggregate = {
        collection: aggregate_collection_metrics(metrics_by_collection[collection])
        for collection in COLLECTIONS
    }
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": settings.hf_embedding_model,
        "prefixes": {"query": "query: ", "document": "passage: "},
        "inputs": {
            "baseline_dir": str(args.baseline_dir),
            "qalam_dir": str(args.qalam_dir),
            "query_file": str(args.queries),
        },
        "collections": {
            BASELINE_COLLECTION: _collection_stats(baseline_chunks),
            QALAM_COLLECTION: _collection_stats(qalam_chunks),
        },
        "queries": {
            "total": len(queries),
            "labeled": sum(query.labeled for query in queries),
            "unlabeled": sum(not query.labeled for query in queries),
        },
        "metrics": aggregate,
        "per_query": per_query,
        "metadata_compatibility": _metadata_compatibility(
            baseline_chunks, qalam_chunks
        ),
        "limitations": [
            "Unlabeled queries are displayed but excluded from relevance metrics.",
            "Metrics compare dense retrieval only; no sparse, RRF, or reranker is used.",
            "Baseline provision_scope is absent and is treated as main.",
            "Qalam article_number may be null for non-article leaf chunks.",
            "No legal answer correctness is assessed; only provision retrieval.",
        ],
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    csv_path = output_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(csv_rows)

    for query in queries:
        _print_query(query, display[query.query_id])
    _print_aggregate(summary)

    print(f"\nOutput directory: {output_dir}")
    print(f"  {csv_path.name}")
    print(f"  {summary_path.name}")
    if summary["queries"]["labeled"] == 0:
        print(
            "\nNo labeled queries were supplied, so no strategy comparison is claimed."
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare in-memory E5 dense retrieval over Azure baseline chunks "
            "and Qalam chunks. No Qdrant connection or writes."
        )
    )
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERY_FILE)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--qalam-dir", type=Path, default=DEFAULT_QALAM_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New output directory; must not already exist. Defaults to a timestamped directory.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Load chunks and validate the query file without loading the embedding model.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
