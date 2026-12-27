"""Cross-lingual hybrid retrieval with Qdrant and FlashRank."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from flashrank import RerankRequest
from qdrant_client import QdrantClient, models

from src.arabic_text import normalize_article_key
from src.config import Settings
from src.embeddings import DenseEmbedder, SparseEmbedder
from src.rag.tracing import observe, update_span
from src.vectorstore import (
    DENSE_VECTOR,
    SPARSE_VECTOR,
    create_qdrant_client,
)

logger = logging.getLogger(__name__)


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    text: str
    law_name_ar: str
    law_name_fr: str | None
    article_number: str
    chapter: str | None
    source_file: str
    chunk_part: int
    chunk_total: int
    retrieval_score: float
    rerank_score: float | None = None
    pages: tuple[int, ...] = ()
    chunk_id: str = ""
    document_id: str = ""
    provision_scope: str = "main"
    parent_hierarchy: tuple[str, ...] = ()
    source_start: int | None = None
    source_end: int | None = None
    amending_law: str | None = None
    amending_article: str | None = None
    target_law: str | None = None
    target_article: str | None = None
    parent_node_id: str = ""

    @property
    def citation_label(self) -> str:
        """Return a citation that never invents an article number."""
        if self.article_number:
            return f"المادة {self.article_number}"
        if self.pages:
            return f"{self.source_file}، صفحة {self.pages[0]}"
        return self.source_file

    @classmethod
    def from_point(cls, point: models.ScoredPoint) -> "RetrievedChunk":
        return cls.from_payload(
            point.payload or {},
            retrieval_score=float(point.score or 0.0),
        )

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, Any],
        *,
        retrieval_score: float = 0.0,
        rerank_score: float | None = None,
    ) -> "RetrievedChunk":
        pages = tuple(
            page
            for page in (_optional_int(value) for value in payload.get("pages") or [])
            if page is not None
        )
        if not pages:
            page_start = _optional_int(payload.get("page_start"))
            page_end = _optional_int(payload.get("page_end"))
            if page_start is not None:
                last_page = page_end if page_end is not None else page_start
                if last_page >= page_start:
                    pages = tuple(range(page_start, last_page + 1))
        parent_hierarchy = tuple(
            str(item).strip()
            for item in payload.get("parent_hierarchy") or []
            if str(item).strip()
        )
        return cls(
            text=str(payload.get("text") or ""),
            law_name_ar=str(payload.get("law_name_ar") or ""),
            law_name_fr=payload.get("law_name_fr"),
            article_number=str(payload.get("article_number") or "").strip(),
            chapter=payload.get("chapter"),
            source_file=str(payload.get("source_file") or ""),
            chunk_part=int(payload.get("chunk_part") or 1),
            chunk_total=int(payload.get("chunk_total") or 1),
            retrieval_score=retrieval_score,
            rerank_score=rerank_score,
            pages=pages,
            chunk_id=str(payload.get("chunk_id") or ""),
            document_id=str(payload.get("document_id") or ""),
            provision_scope=str(payload.get("provision_scope") or "main"),
            parent_hierarchy=parent_hierarchy,
            source_start=_optional_int(payload.get("source_start")),
            source_end=_optional_int(payload.get("source_end")),
            amending_law=payload.get("amending_law"),
            amending_article=payload.get("amending_article"),
            target_law=payload.get("target_law"),
            target_article=payload.get("target_article"),
            parent_node_id=str(payload.get("parent_node_id") or ""),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "article_number": self.article_number,
            "citation_label": self.citation_label,
            "law_name_ar": self.law_name_ar,
            "law_name_fr": self.law_name_fr,
            "source_file": self.source_file,
            "provision_scope": self.provision_scope,
            "parent_node_id": self.parent_node_id,
            "parent_hierarchy": list(self.parent_hierarchy),
            "chapter": self.chapter,
            "chunk_part": self.chunk_part,
            "chunk_total": self.chunk_total,
            "pages": list(self.pages),
            "source_start": self.source_start,
            "source_end": self.source_end,
            "amending_law": self.amending_law,
            "amending_article": self.amending_article,
            "target_law": self.target_law,
            "target_article": self.target_article,
            "retrieval_score": round(self.retrieval_score, 4),
            "rerank_score": (
                round(self.rerank_score, 4)
                if self.rerank_score is not None
                else None
            ),
        }


def _chunk_dedupe_key(chunk: RetrievedChunk) -> tuple[str, ...]:
    """Return the exact chunk identity used for de-duplication.

    Only identical chunk IDs are merged. Legacy rows without an ID fall back
    to source, article, part, and text so distinct provisions never collapse.
    """
    if chunk.chunk_id:
        return ("chunk", chunk.chunk_id)
    return (
        "legacy",
        chunk.source_file,
        chunk.article_number,
        str(chunk.chunk_part),
        chunk.text,
    )


def _rrf_merge(
    primary: Sequence[RetrievedChunk],
    alternative: Sequence[RetrievedChunk],
    *,
    k: int = 60,
    primary_weight: float = 1.0,
    alternative_weight: float = 0.5,
) -> list[RetrievedChunk]:
    """Merge ranked candidate lists with reciprocal rank fusion.

    All unique candidates are retained. The fused score replaces the raw
    Qdrant score so downstream fallback ordering remains meaningful.
    """
    chunks: dict[tuple[str, ...], RetrievedChunk] = {}
    scores: dict[tuple[str, ...], float] = {}
    order: list[tuple[str, ...]] = []
    for weight, candidates in (
        (primary_weight, primary),
        (alternative_weight, alternative),
    ):
        for rank, chunk in enumerate(candidates, start=1):
            key = _chunk_dedupe_key(chunk)
            if key not in chunks:
                chunks[key] = chunk
                order.append(key)
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)

    merged = [
        replace(chunks[key], retrieval_score=scores[key]) for key in order
    ]
    merged.sort(key=lambda chunk: chunk.retrieval_score, reverse=True)
    return merged


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        *,
        dense: DenseEmbedder | None = None,
        sparse: SparseEmbedder | None = None,
        client: QdrantClient | None = None,
        ranker: Any | None = None,
    ) -> None:
        self._settings = settings
        self._dense = dense or DenseEmbedder(settings)
        self._sparse = sparse or SparseEmbedder(settings)
        self._client = client or create_qdrant_client(settings)
        self._ranker = ranker

    @property
    def settings(self) -> Settings:
        return self._settings

    @observe(
        name="hybrid-retrieval",
        as_type="retriever",
        capture_input=False,
        capture_output=False,
    )
    def retrieve(
        self,
        query_ar: str,
        *,
        law_name: str | None = None,
        article_number: str | None = None,
    ) -> list[RetrievedChunk]:
        candidates, retrieved_count = self._retrieve_candidates(
            query_ar,
            law_name=law_name,
            article_number=article_number,
        )
        final = self._rerank(query_ar, candidates)

        update_span(
            input={
                "query_ar": query_ar,
                "law_name": law_name,
                "article_number": article_number,
            },
            output={"articles": [chunk.summary() for chunk in final]},
            metadata={
                "collection": self._settings.qdrant_collection,
                "prefetch_limit": self._settings.retrieval_prefetch_limit,
                "retrieval_top_k": self._settings.retrieval_top_k,
                "rerank_top_k": self._settings.rerank_top_k,
                "retrieved_count": retrieved_count,
                "deduplicated_count": len(candidates),
                "returned_count": len(final),
            },
        )
        return final

    @observe(
        name="multi-query-hybrid-retrieval",
        as_type="retriever",
        capture_input=False,
        capture_output=False,
    )
    def retrieve_multi_query(
        self,
        query_ar: str,
        alternative_query_ar: str | None = None,
        *,
        law_name: str | None = None,
        article_number: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve with the original query plus one conservative reformulation.

        Candidates are merged with rank-based reciprocal rank fusion before the
        existing reranker runs. Every unique candidate from either query is
        preserved; the original query remains the reranking query and gets the
        larger RRF weight. When no distinct alternative is available this is
        exactly :meth:`retrieve`.
        """
        primary = query_ar.strip()
        alternative = (alternative_query_ar or "").strip()
        if not primary:
            return []
        if not alternative or alternative == primary:
            return self.retrieve(
                primary,
                law_name=law_name,
                article_number=article_number,
            )

        primary_candidates, primary_retrieved = self._retrieve_candidates(
            primary,
            law_name=law_name,
            article_number=article_number,
        )
        alternative_candidates: list[RetrievedChunk] = []
        alternative_retrieved = 0
        try:
            alternative_candidates, alternative_retrieved = (
                self._retrieve_candidates(
                    alternative,
                    law_name=law_name,
                    article_number=article_number,
                )
            )
        except Exception:
            logger.warning(
                "Alternative query retrieval failed; keeping the original "
                "candidates only.",
                exc_info=True,
            )

        merged = _rrf_merge(primary_candidates, alternative_candidates)
        final = self._rerank(primary, merged)

        update_span(
            input={
                "query_ar": primary,
                "alternative_query_ar": alternative,
                "law_name": law_name,
                "article_number": article_number,
            },
            output={"articles": [chunk.summary() for chunk in final]},
            metadata={
                "collection": self._settings.qdrant_collection,
                "prefetch_limit": self._settings.retrieval_prefetch_limit,
                "retrieval_top_k": self._settings.retrieval_top_k,
                "rerank_top_k": self._settings.rerank_top_k,
                "primary_retrieved_count": primary_retrieved,
                "alternative_retrieved_count": alternative_retrieved,
                "primary_candidate_count": len(primary_candidates),
                "alternative_candidate_count": len(alternative_candidates),
                "merged_candidate_count": len(merged),
                "returned_count": len(final),
                "fusion": "rrf",
                "primary_weight": 1.0,
                "alternative_weight": 0.5,
            },
        )
        return final

    def _retrieve_candidates(
        self,
        query_ar: str,
        *,
        law_name: str | None = None,
        article_number: str | None = None,
    ) -> tuple[list[RetrievedChunk], int]:
        if not query_ar.strip():
            return [], 0

        dense_vector = self._dense.embed_query(query_ar)
        sparse_vector = self._sparse.embed_query(query_ar)
        query_filter = self._build_filter(law_name, article_number)

        try:
            response = self._client.query_points(
                collection_name=self._settings.qdrant_collection,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector,
                        using=DENSE_VECTOR,
                        limit=self._settings.retrieval_prefetch_limit,
                    ),
                    models.Prefetch(
                        query=sparse_vector,
                        using=SPARSE_VECTOR,
                        limit=self._settings.retrieval_prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=query_filter,
                limit=self._settings.retrieval_top_k,
                with_payload=True,
            )
        except Exception as exc:  # pragma: no cover - depends on remote Qdrant
            if "not found" in str(exc).casefold():
                raise RuntimeError(
                    f"Qdrant collection '{self._settings.qdrant_collection}' "
                    "does not exist. Run the ingestion CLI first."
                ) from exc
            raise

        retrieved = [
            chunk
            for point in response.points
            if (chunk := RetrievedChunk.from_point(point)).text
        ]
        unique: list[RetrievedChunk] = []
        seen_keys: set[tuple[str, ...]] = set()
        for chunk in retrieved:
            key = _chunk_dedupe_key(chunk)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            unique.append(chunk)
        return unique, len(retrieved)

    @observe(
        name="provision-context-expansion",
        as_type="chain",
        capture_input=False,
        capture_output=False,
    )
    def expand_provision_context(
        self,
        seeds: Sequence[RetrievedChunk],
        *,
        max_chunks: int | None = None,
    ) -> list[RetrievedChunk]:
        """Complete retrieved provisions with their own neighboring chunks.

        This is context assembly only: ranking, scores, and the selected seed
        chunks are preserved. Distinct documents, article nodes, scopes, and
        amendments are never merged.
        """
        if not seeds:
            return []
        limit = (
            max_chunks
            if max_chunks is not None
            else int(getattr(self._settings, "rag_context_max_chunks", 5))
        )
        fetch_limit = int(
            getattr(self._settings, "rag_context_fetch_limit", 64)
        )
        expanded = expand_provision_context(
            self._client,
            self._settings.qdrant_collection,
            seeds,
            max_chunks=limit,
            fetch_limit=fetch_limit,
        )
        update_span(
            output={
                "seed_count": len(seeds),
                "expanded_count": len(expanded),
                "seed_chunk_ids": [chunk.chunk_id for chunk in seeds],
                "expanded_chunk_ids": [chunk.chunk_id for chunk in expanded],
            },
            metadata={"max_chunks": limit},
        )
        return expanded

    @observe(
        name="flashrank-rerank",
        as_type="chain",
        capture_input=False,
        capture_output=False,
    )
    def _rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        top_k = min(self._settings.rerank_top_k, len(chunks))
        try:
            ranker = self._get_ranker()
            passages = [
                {
                    "id": str(index),
                    "text": chunk.text,
                    "meta": {"article_number": chunk.article_number},
                }
                for index, chunk in enumerate(chunks)
            ]
            results = ranker.rerank(
                RerankRequest(query=query, passages=passages)
            )
        except Exception:
            logger.warning(
                "FlashRank reranking failed; keeping Qdrant RRF order.",
                exc_info=True,
            )
            final = chunks[:top_k]
            update_span(
                input={"query": query, "count": len(chunks)},
                output={"articles": [chunk.summary() for chunk in final]},
                metadata={"reranker": "fallback", "rerank_depth": top_k, "returned_count": len(final)},
            )
            return final

        reranked: list[RetrievedChunk] = []
        for result in results[:top_k]:
            try:
                index = int(result["id"])
                score = float(result["score"])
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= index < len(chunks):
                reranked.append(replace(chunks[index], rerank_score=score))

        final = reranked or chunks[:top_k]
        pinned_key = self._chunk_key(chunks[0])
        pinned = False
        if all(self._chunk_key(chunk) != pinned_key for chunk in final):
            # RRF already found the strongest hybrid hit; the cross-encoder
            # can still demote it, so keep it in the final context.
            pinned_chunk = next(
                (chunk for chunk in reranked if self._chunk_key(chunk) == pinned_key),
                chunks[0],
            )
            final = [pinned_chunk, *final][:top_k]
            pinned = True

        update_span(
            input={"query": query, "count": len(chunks)},
            output={"articles": [chunk.summary() for chunk in final]},
            metadata={
                "reranker": "flashrank",
                "reranker_model": self._settings.flashrank_model,
                "rerank_depth": top_k,
                "recall_guard": pinned,
                "returned_count": len(final),
            },
        )
        return final

    @staticmethod
    def _chunk_key(chunk: RetrievedChunk) -> tuple[str, ...]:
        return _chunk_dedupe_key(chunk)

    def _get_ranker(self) -> Any:
        if self._ranker is None:
            from flashrank import Ranker

            cache_dir = self._settings.cache_dir / "flashrank"
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._ranker = Ranker(
                model_name=self._settings.flashrank_model,
                cache_dir=str(cache_dir),
                log_level="WARNING",
            )
        return self._ranker

    @staticmethod
    def _build_filter(
        law_name: str | None,
        article_number: str | None,
    ) -> models.Filter | None:
        conditions: list[Any] = []
        if law_name:
            conditions.append(
                models.FieldCondition(
                    key="law_name_ar",
                    match=models.MatchValue(value=law_name),
                )
            )
        if article_number:
            value = normalize_article_key(article_number)
            if value is None:
                logger.warning(
                    "Ignoring unrecognized article filter value %r.", article_number
                )
                return models.Filter(must=conditions) if conditions else None
            # Qalam chunks store the bare article value; the Azure baseline stored
            # a label-prefixed value. Match both forms during the transition.
            article_values = (value, f"المادة {value}", f"الفصل {value}")
            conditions.append(
                models.Filter(
                    should=[
                        models.FieldCondition(
                            key="article_number",
                            match=models.MatchValue(value=article_value),
                        )
                        for article_value in article_values
                    ]
                )
            )
        return models.Filter(must=conditions) if conditions else None


def provision_identity(chunk: RetrievedChunk) -> tuple[str, ...]:
    """Return the stable legal identity used for context expansion.

    Article number alone is not an identity: document, article node, scope,
    and amendment/reference metadata must all match.
    """
    return (
        chunk.document_id or chunk.source_file,
        chunk.parent_node_id,
        normalize_article_key(chunk.article_number) or "",
        chunk.provision_scope,
        chunk.amending_law or "",
        chunk.amending_article or "",
        chunk.target_law or "",
        chunk.target_article or "",
    )


def _source_order(chunk: RetrievedChunk) -> tuple[int, int, str]:
    return (
        chunk.source_start if chunk.source_start is not None else 10**9,
        chunk.chunk_part,
        chunk.chunk_id,
    )


def _provision_filter(seed: RetrievedChunk) -> models.Filter:
    article_value = (
        normalize_article_key(seed.article_number) or seed.article_number
    )
    must: list[Any] = [
        models.Filter(
            should=[
                models.FieldCondition(
                    key="article_number",
                    match=models.MatchValue(value=value),
                )
                for value in (
                    article_value,
                    f"المادة {article_value}",
                    f"الفصل {article_value}",
                )
            ]
        ),
        models.FieldCondition(
            key="provision_scope",
            match=models.MatchValue(value=seed.provision_scope),
        ),
    ]
    if seed.document_id:
        must.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=seed.document_id),
            )
        )
    else:
        must.append(
            models.FieldCondition(
                key="source_file",
                match=models.MatchValue(value=seed.source_file),
            )
        )
    if seed.parent_node_id:
        must.append(
            models.FieldCondition(
                key="parent_node_id",
                match=models.MatchValue(value=seed.parent_node_id),
            )
        )
    return models.Filter(must=must)


def _fetch_identity_group(
    client: QdrantClient,
    collection: str,
    seed: RetrievedChunk,
    *,
    fetch_limit: int,
) -> list[RetrievedChunk]:
    records: list[Any] = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection,
            scroll_filter=_provision_filter(seed),
            limit=fetch_limit,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        records.extend(batch)
        if offset is None or len(records) >= fetch_limit or not batch:
            break
    identity = provision_identity(seed)
    chunks = [
        RetrievedChunk.from_payload(record.payload or {}) for record in records
    ]
    return [
        chunk
        for chunk in chunks
        if chunk.text and provision_identity(chunk) == identity
    ]


def expand_provision_context(
    client: QdrantClient,
    collection: str,
    seeds: Sequence[RetrievedChunk],
    *,
    max_chunks: int = 5,
    fetch_limit: int = 64,
) -> list[RetrievedChunk]:
    """Expand each retrieved provision to all chunks sharing its legal identity.

    Every unique retrieved seed is preserved even when expansion cannot add
    context. Article chunks are grouped by complete legal identity (document,
    node, normalized article, scope, and amendment/reference metadata) and
    ordered by source position. Null-article seeds remain separate singleton
    groups and are never merged with one another.

    ``max_chunks`` caps the total context by limiting how many non-seed chunks
    are added. Extra chunks are allocated round-robin across groups so one long
    article cannot consume the budget before a later relevant article is kept.
    """
    if not seeds:
        return []
    max_chunks = max(1, int(max_chunks))
    fetch_limit = max(1, int(fetch_limit))

    unique_seeds: list[RetrievedChunk] = []
    seen_seed_keys: set[tuple[str, ...]] = set()
    for seed in seeds:
        key = _chunk_dedupe_key(seed)
        if key in seen_seed_keys:
            continue
        seen_seed_keys.add(key)
        unique_seeds.append(seed)

    group_defs: list[tuple[tuple[str, ...], list[RetrievedChunk]]] = []
    group_positions: dict[tuple[str, ...], int] = {}
    for seed in unique_seeds:
        if normalize_article_key(seed.article_number) is None:
            key = ("__singleton__", *_chunk_dedupe_key(seed))
        else:
            key = provision_identity(seed)
        if key not in group_positions:
            group_positions[key] = len(group_defs)
            group_defs.append((key, []))
        group_defs[group_positions[key]][1].append(seed)

    resolved_groups: list[list[RetrievedChunk]] = []
    for key, group_seeds in group_defs:
        if key[0] == "__singleton__":
            resolved_groups.append(list(group_seeds))
            continue

        seed_by_key = {
            _chunk_dedupe_key(chunk): chunk for chunk in group_seeds
        }
        try:
            fetched = _fetch_identity_group(
                client,
                collection,
                group_seeds[0],
                fetch_limit=fetch_limit,
            )
        except Exception:
            logger.warning(
                "Provision context expansion failed; keeping retrieved seeds.",
                exc_info=True,
            )
            fetched = []

        merged: dict[tuple[str, ...], RetrievedChunk] = {}
        for chunk in fetched:
            merged[_chunk_dedupe_key(chunk)] = chunk
        # Never lose a seed, even if a fetch returned an incomplete group.
        merged.update(seed_by_key)
        resolved_groups.append(
            sorted(merged.values(), key=_source_order)
        )

    # Every unique seed is selected up front. The budget only governs how many
    # additional chunks may be added.
    selected: dict[tuple[str, ...], RetrievedChunk] = {
        _chunk_dedupe_key(seed): seed for seed in unique_seeds
    }
    if len(selected) < max_chunks:
        added = True
        while added and len(selected) < max_chunks:
            added = False
            for group in resolved_groups:
                for chunk in group:
                    key = _chunk_dedupe_key(chunk)
                    if key in selected:
                        continue
                    selected[key] = chunk
                    added = True
                    break
                if len(selected) >= max_chunks:
                    break

    if len(selected) < sum(len(group) for group in resolved_groups):
        logger.info(
            "Provision context capped at %s chunks (seed count %s).",
            max_chunks,
            len(unique_seeds),
        )

    result: list[RetrievedChunk] = []
    seen: set[tuple[str, ...]] = set()
    for group in resolved_groups:
        for chunk in group:
            key = _chunk_dedupe_key(chunk)
            if key not in selected or key in seen:
                continue
            seen.add(key)
            result.append(selected[key])
    return result
