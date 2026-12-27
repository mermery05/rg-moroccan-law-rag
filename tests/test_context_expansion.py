"""Regression tests for fair, identity-safe provision context expansion."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from qdrant_client import models

from src.arabic_text import normalize_article_key
from src.rag.retriever import RetrievedChunk, expand_provision_context


def _payload(
    article: str,
    chunk_id: str,
    *,
    part: int = 1,
    total: int = 1,
    source_start: int = 0,
    text: str | None = None,
    source_file: str = "code_travail.pdf",
    scope: str = "main",
    parent_node_id: str | None = None,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "document_id": "doc-hash",
        "parent_node_id": parent_node_id or f"node-{article}",
        "article_number": article,
        "law_name_ar": "مدونة الشغل",
        "law_name_fr": "Code du Travail",
        "source_file": source_file,
        "chapter": None,
        "chunk_part": part,
        "chunk_total": total,
        "pages": [64],
        "text": text if text is not None else f"المادة {article} الجزء {part}",
        "provision_scope": scope,
        "parent_hierarchy": ["الباب الأول"],
        "source_start": source_start,
        "source_end": source_start + 10,
        "amending_law": None,
        "amending_article": None,
        "target_law": None,
        "target_article": None,
    }


class _FilterAwareClient:
    """Minimal Qdrant scroll double that honors the provision filter."""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.payloads = payloads
        self.calls = 0

    @staticmethod
    def _criteria(scroll_filter: models.Filter) -> dict[str, Any]:
        articles: set[str] = set()
        criteria: dict[str, Any] = {}
        for condition in scroll_filter.must:
            if isinstance(condition, models.Filter):
                for nested in condition.should:
                    if isinstance(nested, models.FieldCondition):
                        value = normalize_article_key(nested.match.value)
                        if value:
                            articles.add(value)
            elif isinstance(condition, models.FieldCondition):
                criteria[condition.key] = condition.match.value
        criteria["articles"] = articles
        return criteria

    def scroll(self, **kwargs: object) -> tuple[list[SimpleNamespace], None]:
        self.calls += 1
        criteria = self._criteria(kwargs["scroll_filter"])  # type: ignore[arg-type]
        matches = []
        for payload in self.payloads:
            article = normalize_article_key(payload["article_number"])
            if article not in criteria["articles"]:
                continue
            if payload.get("provision_scope") != criteria.get("provision_scope"):
                continue
            if "document_id" in criteria:
                if payload.get("document_id") != criteria["document_id"]:
                    continue
            elif payload.get("source_file") != criteria.get("source_file"):
                continue
            if "parent_node_id" in criteria:
                if payload.get("parent_node_id") != criteria["parent_node_id"]:
                    continue
            matches.append(SimpleNamespace(payload=payload))
        return matches, None


def _chunk(payload: dict[str, Any], *, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk.from_payload(payload, retrieval_score=score)


def _construction_worker_context() -> tuple[list[dict[str, Any]], list[RetrievedChunk]]:
    # Exact live reproduction query (Darija):
    # "أنا خدام فشركة ديال البناء، ونهار الراحة ديالي جا مع نهار السوق.
    #  واش يقدر المشغل يخلصني فداك النهار؟"
    # The live top-5 seeds were Article 586 (x2), 762, 366, and 160. Here a
    # 206 seed stands in for neighboring Article 160; the long 586 article is
    # the one that used to consume the whole expansion budget.
    payloads: list[dict[str, Any]] = [
        _payload("206", "206-1", source_start=100, text="المادة 206 الراحة الأسبوعية"),
        _payload("762", "762-1", source_start=200, text="المادة 762 الملاحظات"),
        _payload("366", "366-1", source_start=300, text="المادة 366 أداء الأجور"),
    ]
    for part in range(1, 31):
        payloads.append(
            _payload(
                "586",
                f"586-{part}",
                part=part,
                total=30,
                source_start=1000 + part,
                text=f"المادة 586 الجزء {part}",
            )
        )
    seeds = [
        _chunk(payloads[0], score=0.5),
        _chunk(payloads[4], score=0.3),
        _chunk(payloads[5], score=0.4),
        _chunk(payloads[1], score=0.2),
        _chunk(payloads[2], score=0.1),
    ]
    return payloads, seeds


def test_article_366_survives_a_long_neighboring_article() -> None:
    payloads, seeds = _construction_worker_context()
    assert [seed.article_number for seed in seeds] == [
        "206",
        "586",
        "586",
        "762",
        "366",
    ]

    expanded = expand_provision_context(
        _FilterAwareClient(payloads),  # type: ignore[arg-type]
        "moroccan_law_qalam_e5_small_v1",
        seeds,
        max_chunks=20,
        fetch_limit=64,
    )

    articles = [chunk.article_number for chunk in expanded]
    assert len(expanded) == 20
    assert "366" in articles
    assert {chunk.chunk_id for chunk in seeds} <= {
        chunk.chunk_id for chunk in expanded
    }
    assert articles.index("206") < articles.index("762") < articles.index("366")
    assert len(set(articles)) == 4
    # The long article consumes only the remaining budget, never the seeds.
    assert articles.count("586") == 17


def test_expansion_allocates_extra_chunks_round_robin() -> None:
    payloads: list[dict[str, Any]] = []
    for part in range(1, 11):
        payloads.append(
            _payload(
                "206",
                f"206-{part}",
                part=part,
                total=10,
                source_start=100 + part,
            )
        )
    for part in range(1, 31):
        payloads.append(
            _payload(
                "586",
                f"586-{part}",
                part=part,
                total=30,
                source_start=1000 + part,
            )
        )
    seeds = [_chunk(payloads[0]), _chunk(payloads[10])]

    expanded = expand_provision_context(
        _FilterAwareClient(payloads),  # type: ignore[arg-type]
        "moroccan_law_qalam_e5_small_v1",
        seeds,
        max_chunks=10,
        fetch_limit=64,
    )

    assert len(expanded) == 10
    assert sum(chunk.article_number == "206" for chunk in expanded) == 5
    assert sum(chunk.article_number == "586" for chunk in expanded) == 5


def test_duplicate_seed_ids_are_deduped_but_every_other_seed_is_kept() -> None:
    payloads, seeds = _construction_worker_context()
    duplicate = [seeds[0], seeds[0], *seeds[1:]]

    expanded = expand_provision_context(
        _FilterAwareClient(payloads),  # type: ignore[arg-type]
        "moroccan_law_qalam_e5_small_v1",
        duplicate,
        max_chunks=20,
        fetch_limit=64,
    )

    ids = [chunk.chunk_id for chunk in expanded]
    assert len(ids) == len(set(ids))
    assert {"206-1", "762-1", "366-1"} <= set(ids)
    assert len(expanded) == 20


def test_null_article_seeds_are_preserved_separately_even_over_budget() -> None:
    first = RetrievedChunk(
        text="حكم عام أول",
        law_name_ar="مدونة التجارة",
        law_name_fr=None,
        article_number="",
        chapter=None,
        source_file="commerce.pdf",
        chunk_part=1,
        chunk_total=1,
        retrieval_score=0.5,
        chunk_id="null-1",
        document_id="commerce-doc",
        pages=(6,),
    )
    second = RetrievedChunk(
        text="حكم عام ثان",
        law_name_ar="مدونة التجارة",
        law_name_fr=None,
        article_number="",
        chapter=None,
        source_file="commerce.pdf",
        chunk_part=1,
        chunk_total=1,
        retrieval_score=0.4,
        chunk_id="null-2",
        document_id="commerce-doc",
        pages=(6,),
    )

    expanded = expand_provision_context(
        _FilterAwareClient([]),  # type: ignore[arg-type]
        "moroccan_law_qalam_e5_small_v1",
        [first, second],
        max_chunks=1,
        fetch_limit=64,
    )

    assert [chunk.chunk_id for chunk in expanded] == ["null-1", "null-2"]
