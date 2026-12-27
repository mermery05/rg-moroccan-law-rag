from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import models

from src.arabic_text import normalize_article_key
from src.config import Settings
from src.embeddings import DenseEmbedder, _ensure_dense_model_registered
from src.rag.graph import GeneratedAnswer, GradeResult, MoroccanLawRAG
from src.rag.prompts import FALLBACK_ANSWERS, format_excerpts
from src.rag.retriever import HybridRetriever, RetrievedChunk
from src.vectorstore import DENSE_VECTOR, SPARSE_VECTOR


def _settings(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "qdrant_collection": "moroccan_law_qalam_e5_small_v1",
        "retrieval_prefetch_limit": 24,
        "retrieval_top_k": 10,
        "rerank_top_k": 5,
        "flashrank_model": "miniReranker_arabic_v1",
        "hf_embedding_model": "intfloat/multilingual-e5-small",
        "hf_embedding_dim": 384,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _payload(
    *,
    chunk_id: str = "chunk-1",
    article_number: str = "363",
    source_file: str = "code_travail.pdf",
    law_name_ar: str = "مدونة الشغل",
    scope: str = "main",
    pages: tuple[int, ...] = (64,),
    text: str = "المادة 363 يجب أداء الأجر.",
    **extra: object,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "chunk_id": chunk_id,
        "document_id": "doc-hash",
        "article_number": article_number,
        "law_name_ar": law_name_ar,
        "law_name_fr": "Code du Travail",
        "source_file": source_file,
        "chapter": "الأجور",
        "chunk_part": 1,
        "chunk_total": 1,
        "pages": list(pages),
        "text": text,
        "provision_scope": scope,
        "parent_hierarchy": ["الباب الأول", "القسم الأول"],
        "source_start": 100,
        "source_end": 180,
        "amending_law": None,
        "amending_article": None,
        "target_law": None,
        "target_article": None,
    }
    payload.update(extra)
    return payload


def _point(**kwargs: object) -> SimpleNamespace:
    score = float(kwargs.pop("score", 0.5))
    return SimpleNamespace(payload=_payload(**kwargs), score=score)


def _chunk(
    *,
    chunk_id: str,
    article_number: str,
    scope: str = "main",
    source_file: str = "law.pdf",
    pages: tuple[int, ...] = (1,),
    text: str = "نص المادة",
    law_name_ar: str = "مدونة التجارة",
    amending_law: str | None = None,
    amending_article: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        law_name_ar=law_name_ar,
        law_name_fr=None,
        article_number=article_number,
        chapter=None,
        source_file=source_file,
        chunk_part=1,
        chunk_total=1,
        retrieval_score=0.5,
        pages=pages,
        chunk_id=chunk_id,
        document_id="doc-hash",
        provision_scope=scope,
        parent_hierarchy=("الباب الأول",),
        source_start=0,
        source_end=len(text),
        amending_law=amending_law,
        amending_article=amending_article,
    )


class _FakeDense:
    def embed_query(self, text: str) -> list[float]:
        return [0.1] * 384


class _FakeSparse:
    def embed_query(self, text: str) -> models.SparseVector:
        return models.SparseVector(indices=[1], values=[1.0])


class _FakeClient:
    def __init__(self, points: list[SimpleNamespace]) -> None:
        self.points = points
        self.calls: list[dict[str, object]] = []

    def query_points(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(points=self.points)


class _ReverseRanker:
    def rerank(self, request: object) -> list[dict[str, object]]:
        passages = list(getattr(request, "passages"))
        return [
            {"id": passage["id"], "score": 1.0 - index * 0.1}
            for index, passage in enumerate(reversed(passages))
        ]


def test_collection_vectors_and_rrf_are_used() -> None:
    settings = _settings(qdrant_collection="custom_qalam_collection")
    client = _FakeClient([_point()])
    retriever = HybridRetriever(
        settings,  # type: ignore[arg-type]
        dense=_FakeDense(),
        sparse=_FakeSparse(),
        client=client,
        ranker=_ReverseRanker(),
    )

    retriever.retrieve("ما هي مدة أداء الأجر؟")

    call = client.calls[0]
    assert call["collection_name"] == "custom_qalam_collection"
    prefetch = call["prefetch"]
    assert [branch.using for branch in prefetch] == [DENSE_VECTOR, SPARSE_VECTOR]
    assert isinstance(call["query"], models.FusionQuery)
    assert call["query"].fusion == models.Fusion.RRF
    assert call["limit"] == settings.retrieval_top_k


def test_default_embedding_configuration_and_dimension_guard() -> None:
    fields = Settings.model_fields
    assert fields["qdrant_collection"].default == "moroccan_law_qalam_e5_small_v1"
    assert fields["hf_embedding_model"].default == "intfloat/multilingual-e5-small"
    assert fields["hf_embedding_dim"].default == 384
    assert fields["rerank_top_k"].default == 5
    assert fields["flashrank_model"].default == "miniReranker_arabic_v1"
    assert fields["rag_context_max_chunks"].default == 5
    env_example = (
        Path(__file__).resolve().parents[1] / ".env.example"
    ).read_text(encoding="utf-8")
    assert "RAG_CONTEXT_MAX_CHUNKS=5" in env_example
    assert DENSE_VECTOR == "dense"
    assert SPARSE_VECTOR == "sparse"

    with pytest.raises(RuntimeError, match="requires HF_EMBEDDING_DIM=384"):
        _ensure_dense_model_registered("intfloat/multilingual-e5-small", 768)


def test_query_prefix_is_applied_exactly_once(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[list[str]] = []

    class FakeTextEmbedding:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def embed(self, texts: list[str], batch_size: int) -> list[np.ndarray]:
            captured.append(list(texts))
            return [np.ones(384, dtype=np.float32) for _ in texts]

    monkeypatch.setattr("src.embeddings.TextEmbedding", FakeTextEmbedding)
    monkeypatch.setattr(
        "src.embeddings._ensure_dense_model_registered", lambda *args: None
    )
    embedder = DenseEmbedder(
        SimpleNamespace(
            hf_embedding_model="intfloat/multilingual-e5-small",
            hf_embedding_dim=384,
            hf_embedding_batch_size=2,
            cache_dir=Path("data/.cache"),
        )  # type: ignore[arg-type]
    )

    embedder.embed_query("ما هي المدة؟")
    embedder.embed_query("query: ما هي المدة؟")
    embedder.embed_documents(["نص", "passage: نص"])

    assert captured[0] == ["query: ما هي المدة؟"]
    assert captured[1] == ["query: ما هي المدة؟"]
    assert captured[2] == ["passage: نص", "passage: نص"]


def test_hybrid_retrieval_reranks_and_deduplicates_exact_chunk_ids() -> None:
    settings = _settings(rerank_top_k=2)
    duplicate = _point(chunk_id="chunk-1", score=0.9)
    client = _FakeClient(
        [
            duplicate,
            _point(chunk_id="chunk-1", score=0.8),
            _point(chunk_id="chunk-2", article_number="364", score=0.7),
        ]
    )
    retriever = HybridRetriever(
        settings,  # type: ignore[arg-type]
        dense=_FakeDense(),
        sparse=_FakeSparse(),
        client=client,
        ranker=_ReverseRanker(),
    )

    chunks = retriever.retrieve("سؤال")

    assert len(chunks) == 2
    assert {chunk.chunk_id for chunk in chunks} == {"chunk-1", "chunk-2"}
    assert all(chunk.rerank_score is not None for chunk in chunks)


def test_retrieved_chunk_preserves_full_provenance() -> None:
    chunk = RetrievedChunk.from_point(
        _point(
            chunk_id="chunk-amendment",
            scope="amendment",
            amending_law="49.15",
            amending_article="2",
            target_law="65.99",
            target_article="363",
        )
    )

    assert chunk.chunk_id == "chunk-amendment"
    assert chunk.document_id == "doc-hash"
    assert chunk.provision_scope == "amendment"
    assert chunk.parent_hierarchy == ("الباب الأول", "القسم الأول")
    assert chunk.source_start == 100
    assert chunk.source_end == 180
    assert chunk.amending_law == "49.15"
    assert chunk.amending_article == "2"
    assert chunk.target_law == "65.99"
    assert chunk.target_article == "363"

    summary = chunk.summary()
    assert summary["citation_label"] == "المادة 363"
    assert summary["pages"] == [64]
    assert summary["provision_scope"] == "amendment"
    assert summary["parent_hierarchy"] == ["الباب الأول", "القسم الأول"]
    assert summary["chunk_id"] == "chunk-amendment"


def test_article_suffixes_and_subdivisions_are_distinct() -> None:
    assert normalize_article_key("المادة ٣٦٣") == "363"
    assert normalize_article_key("الفصل 363") == "363"
    assert normalize_article_key("389 bis") == "389 مكرر"
    assert normalize_article_key("389 مكرر") == "389 مكرر"
    assert normalize_article_key("389") != normalize_article_key("389 مكرر")
    assert normalize_article_key("392-10") == "392-10"
    assert normalize_article_key("392-1") != normalize_article_key("392-10")
    assert normalize_article_key("المادة 392-10") == "392-10"

    query_filter = HybridRetriever._build_filter(None, "389 bis")
    assert query_filter is not None
    article_filter = query_filter.must[0]
    values = {
        condition.match.value
        for condition in article_filter.should
        if isinstance(condition, models.FieldCondition)
    }
    assert "389 مكرر" in values
    assert "389" not in values


def test_cited_groups_do_not_merge_suffixes_or_amendment_scopes() -> None:
    chunks = [
        _chunk(chunk_id="main", article_number="389"),
        _chunk(chunk_id="repeated", article_number="389 مكرر"),
        _chunk(
            chunk_id="amendment",
            article_number="389",
            scope="amendment",
            amending_law="49.15",
            amending_article="2",
        ),
    ]

    base_groups = MoroccanLawRAG._cited_groups(["389"], chunks)
    assert {group[0].chunk_id for group in base_groups} == {"main", "amendment"}

    repeated_groups = MoroccanLawRAG._cited_groups(["389 bis"], chunks)
    assert [group[0].chunk_id for group in repeated_groups] == ["repeated"]


def test_null_article_chunks_are_cited_by_document_and_page() -> None:
    first = RetrievedChunk.from_point(
        _point(
            chunk_id="commerce-p6-a",
            article_number="",
            source_file="commerce.pdf",
            law_name_ar="مدونة التجارة",
            pages=(6,),
            text="يعتبر راشدا كل شخص بلغ سن الرشد.",
        )
    )
    second = RetrievedChunk.from_point(
        _point(
            chunk_id="commerce-p6-b",
            article_number="",
            source_file="commerce.pdf",
            law_name_ar="مدونة التجارة",
            pages=(6,),
            text="تحدد جميع الآجال المنصوص عليها في هذا القانون.",
        )
    )

    assert first.article_number == ""
    assert first.citation_label == "commerce.pdf، صفحة 6"
    assert "المادة" not in first.citation_label

    excerpt = format_excerpts([first, second])
    assert "commerce.pdf، صفحة 6" in excerpt
    assert "article_number: (none" in excerpt

    groups = MoroccanLawRAG._cited_groups(
        ["commerce.pdf، صفحة 6"], [first, second]
    )
    assert len(groups) == 2
    assert {group[0].chunk_id for group in groups} == {
        "commerce-p6-a",
        "commerce-p6-b",
    }


class _QueueClient:
    def __init__(self, batches: list[list[SimpleNamespace]]) -> None:
        self.batches = list(batches)
        self.calls: list[dict[str, object]] = []

    def query_points(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(points=self.batches.pop(0))


class _RecordingRanker:
    def __init__(self) -> None:
        self.requests: list[object] = []

    def rerank(self, request: object) -> list[dict[str, object]]:
        self.requests.append(request)
        passages = list(getattr(request, "passages"))
        return [
            {"id": passage["id"], "score": 1.0 - index * 0.1}
            for index, passage in enumerate(passages)
        ]


def test_multi_query_merges_rrf_candidates_before_reranking() -> None:
    settings = _settings(rerank_top_k=3)
    client = _QueueClient(
        [
            [
                _point(chunk_id="A", score=0.9),
                _point(chunk_id="B", score=0.8),
            ],
            [
                _point(chunk_id="C", score=0.9),
                _point(chunk_id="A", score=0.7),
            ],
        ]
    )
    ranker = _RecordingRanker()
    retriever = HybridRetriever(
        settings,  # type: ignore[arg-type]
        dense=_FakeDense(),
        sparse=_FakeSparse(),
        client=client,
        ranker=ranker,
    )

    chunks = retriever.retrieve_multi_query(
        "ما هي مدة أداء الأجر؟",
        "ما هو الأجل القانوني لدفع الأجر؟",
    )

    assert len(client.calls) == 2
    assert [chunk.chunk_id for chunk in chunks] == ["A", "B", "C"]
    assert len({chunk.chunk_id for chunk in chunks}) == 3
    scores = {chunk.chunk_id: chunk.retrieval_score for chunk in chunks}
    assert scores["A"] == pytest.approx(1 / 61 + 0.5 / 62)
    assert scores["B"] == pytest.approx(1 / 62)
    assert scores["C"] == pytest.approx(0.5 / 61)
    assert len(ranker.requests) == 1
    assert getattr(ranker.requests[0], "query") == "ما هي مدة أداء الأجر؟"
    assert len(getattr(ranker.requests[0], "passages")) == 3


def test_multi_query_falls_back_to_single_retrieval_without_alternative() -> None:
    settings = _settings()
    client = _FakeClient([_point(chunk_id="A")])
    retriever = HybridRetriever(
        settings,  # type: ignore[arg-type]
        dense=_FakeDense(),
        sparse=_FakeSparse(),
        client=client,
        ranker=_ReverseRanker(),
    )

    chunks = retriever.retrieve_multi_query("سؤال", "   ")

    assert len(client.calls) == 1
    assert [chunk.chunk_id for chunk in chunks] == ["A"]


def test_multi_query_keeps_primary_candidates_when_alternative_fails() -> None:
    class _SecondCallFailsClient:
        def __init__(self) -> None:
            self.calls = 0

        def query_points(self, **kwargs: object) -> SimpleNamespace:
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(points=[_point(chunk_id="A")])
            raise RuntimeError("alternative query failed")

    settings = _settings()
    client = _SecondCallFailsClient()
    retriever = HybridRetriever(
        settings,  # type: ignore[arg-type]
        dense=_FakeDense(),
        sparse=_FakeSparse(),
        client=client,  # type: ignore[arg-type]
        ranker=_ReverseRanker(),
    )

    chunks = retriever.retrieve_multi_query("سؤال", "سؤال بديل")

    assert client.calls == 2
    assert [chunk.chunk_id for chunk in chunks] == ["A"]


class _AnswerLLM:
    def __init__(self, generated: GeneratedAnswer) -> None:
        self._generated = generated

    def complete_json(self, **kwargs: object) -> GeneratedAnswer:
        return self._generated


def test_graph_citations_keep_provenance_and_null_article_identity() -> None:
    article_chunk = _chunk(chunk_id="article-chunk", article_number="363")
    article_rag = MoroccanLawRAG(
        settings=SimpleNamespace(),  # type: ignore[arg-type]
        retriever=SimpleNamespace(),  # type: ignore[arg-type]
        llm=_AnswerLLM(
            GeneratedAnswer(
                supporting_quotes=["نص المادة"],
                answer="يجب أداء الأجر.",
                used_articles=["363"],
                evidence_status="sufficient",
                confidence_score=0.9,
            )
        ),  # type: ignore[arg-type]
    )
    article_response = article_rag._generate_answer(
        {
            "question": "متى يؤدي المشغل الأجر؟",
            "language": "ar",
            "relevant": True,
            "chunks": [article_chunk],
        }
    )

    citation = article_response["citations"][0]
    assert citation["article_number"] == "363"
    assert citation["citation_label"] == "المادة 363"
    assert citation["source_file"] == "law.pdf"
    assert citation["document_id"] == "doc-hash"
    assert citation["provision_scope"] == "main"
    assert citation["parent_hierarchy"] == ["الباب الأول"]
    assert citation["page_start"] == 1
    assert citation["source_start"] == 0
    assert citation["chunk_ids"] == ["article-chunk"]
    assert article_response["official_arabic_excerpt"] == "نص المادة"

    null_chunks = [
        _chunk(
            chunk_id="commerce-p6-a",
            article_number="",
            source_file="commerce.pdf",
            pages=(6,),
            text="يعتبر راشدا كل شخص بلغ سن الرشد.",
        ),
        _chunk(
            chunk_id="commerce-p6-b",
            article_number="",
            source_file="commerce.pdf",
            pages=(6,),
            text="تحدد جميع الآجال المنصوص عليها في هذا القانون.",
        ),
    ]
    null_rag = MoroccanLawRAG(
        settings=SimpleNamespace(),  # type: ignore[arg-type]
        retriever=SimpleNamespace(),  # type: ignore[arg-type]
        llm=_AnswerLLM(
            GeneratedAnswer(
                supporting_quotes=["يعتبر راشدا كل شخص بلغ سن الرشد."],
                answer="يعتبر الشخص راشدا ببلوغه سن الرشد.",
                used_articles=["commerce.pdf، صفحة 6"],
                evidence_status="sufficient",
                confidence_score=0.8,
            )
        ),  # type: ignore[arg-type]
    )
    null_response = null_rag._generate_answer(
        {
            "question": "ما هو سن الرشد التجاري؟",
            "language": "ar",
            "relevant": True,
            "chunks": null_chunks,
        }
    )

    assert len(null_response["citations"]) == 2
    assert all(
        citation["article_number"] is None
        for citation in null_response["citations"]
    )
    assert all(
        citation["citation_label"] == "commerce.pdf، صفحة 6"
        for citation in null_response["citations"]
    )
    assert "المادة" not in null_response["citations"][0]["citation_label"]


def test_graph_abstains_when_no_evidence_supports_the_question() -> None:
    class _AbstainingLLM:
        def complete_json(self, **kwargs: object) -> GradeResult:
            return GradeResult(relevant=False, reason="No supporting excerpt.")

    rag = MoroccanLawRAG(
        settings=SimpleNamespace(),  # type: ignore[arg-type]
        retriever=SimpleNamespace(),  # type: ignore[arg-type]
        llm=_AbstainingLLM(),  # type: ignore[arg-type]
    )
    state = {
        "question": "ما هي عقوبة جريمة لا وجود لها في النصوص؟",
        "language": "ar",
        "chunks": [],
    }

    graded = rag._grade_documents(state)  # type: ignore[arg-type]
    response = rag._generate_answer({**state, **graded})  # type: ignore[arg-type]

    assert graded == {
        "relevant": False,
        "evidence_status": "no_match",
        "grade_reason": "No chunks retrieved.",
    }
    assert response["citations"] == []
    assert response["confidence_score"] == 0.0
    assert response["answer"] == FALLBACK_ANSWERS["ar"]
