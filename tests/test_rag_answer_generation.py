"""Phase 4 functional tests for grounded legal answer generation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.arabic_text import detect_darija
from src.rag.graph import (
    GeneratedAnswer,
    GradeResult,
    MoroccanLawRAG,
    QueryAnalysis,
    _AnswerCache,
)
from src.rag.prompts import (
    ARTICLE_180_CLARIFICATIONS,
    INSUFFICIENCY_NOTES,
    TRADUCTION_DISCLAIMER,
    TRADUCTION_DISCLAIMER_EN,
    answer_system,
    fallback_answer,
    grader_system,
)
from src.rag.retriever import RetrievedChunk, expand_provision_context

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTICLE_180_FILE = (
    PROJECT_ROOT / "data/qalam_final_chunks/loi bancaire ar 22 V2 web.chunks.json"
)
ANSWER_KEYS = {
    "answer",
    "official_arabic_excerpt",
    "citations",
    "confidence_score",
    "language",
    "latency_ms",
}


def _chunk(
    chunk_id: str,
    *,
    article_number: str = "363",
    text: str = "نص المادة",
    chunk_part: int = 1,
    chunk_total: int = 1,
    scope: str = "main",
    source_file: str = "law.pdf",
    pages: tuple[int, ...] = (64,),
    law_name_ar: str = "مدونة الشغل",
    document_id: str = "doc-hash",
    parent_node_id: str = "node-363",
    source_start: int = 100,
    amending_law: str | None = None,
    amending_article: str | None = None,
    target_law: str | None = None,
    target_article: str | None = None,
    retrieval_score: float = 0.5,
    rerank_score: float | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        law_name_ar=law_name_ar,
        law_name_fr="Code du Travail",
        article_number=article_number,
        chapter=None,
        source_file=source_file,
        chunk_part=chunk_part,
        chunk_total=chunk_total,
        retrieval_score=retrieval_score,
        rerank_score=rerank_score,
        pages=pages,
        chunk_id=chunk_id,
        document_id=document_id,
        provision_scope=scope,
        parent_hierarchy=("الباب الأول",),
        source_start=source_start,
        source_end=source_start + len(text),
        amending_law=amending_law,
        amending_article=amending_article,
        target_law=target_law,
        target_article=target_article,
        parent_node_id=parent_node_id,
    )


class _StaticRetriever:
    def __init__(
        self,
        chunks: list[RetrievedChunk],
        expanded: list[RetrievedChunk] | None = None,
    ) -> None:
        self.chunks = chunks
        self.expanded = expanded
        self.queries: list[tuple[str, str | None, str | None]] = []
        self.expand_calls = 0

    def retrieve(
        self,
        query_ar: str,
        *,
        law_name: str | None = None,
        article_number: str | None = None,
    ) -> list[RetrievedChunk]:
        self.queries.append((query_ar, law_name, article_number))
        return list(self.chunks)

    def expand_provision_context(
        self, seeds: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        self.expand_calls += 1
        if self.expanded is not None:
            return list(self.expanded)
        return list(seeds)


class _ScriptedLLM:
    def __init__(
        self,
        *,
        analysis: QueryAnalysis | None = None,
        grade: GradeResult | None = None,
        generated: GeneratedAnswer | None = None,
        fail_on: type[Any] | None = None,
    ) -> None:
        self.analysis = analysis or QueryAnalysis(
            language="ar", translated_query_ar="سؤال قانوني"
        )
        self.grade = grade or GradeResult(
            relevant=True,
            evidence_status="sufficient",
            reason="direct support",
        )
        self.generated = generated
        self.fail_on = fail_on
        self.calls: list[type[Any]] = []

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        response_model: type[Any],
        max_tokens: int,
    ) -> Any:
        self.calls.append(response_model)
        if response_model is self.fail_on:
            raise RuntimeError("malformed model output")
        if response_model is QueryAnalysis:
            return self.analysis
        if response_model is GradeResult:
            return self.grade
        if response_model is GeneratedAnswer:
            assert self.generated is not None
            return self.generated
        raise AssertionError(f"Unexpected response model: {response_model}")


def _rag(
    retriever: _StaticRetriever,
    llm: _ScriptedLLM,
    settings: SimpleNamespace | None = None,
) -> MoroccanLawRAG:
    return MoroccanLawRAG(
        settings=settings or SimpleNamespace(),  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
    )


def _grounded_answer(text: str) -> GeneratedAnswer:
    return GeneratedAnswer(
        supporting_quotes=[text],
        answer="يجب على المشغل أداء الأجر في الأجل القانوني.",
        used_articles=["363"],
        evidence_status="sufficient",
    )


def _article_180_payloads() -> list[dict[str, Any]]:
    chunks = json.loads(ARTICLE_180_FILE.read_text(encoding="utf-8"))
    return [chunk for chunk in chunks if chunk.get("article_number") == "180"]


class _ScrollClient:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.payloads = payloads

    def scroll(self, **kwargs: object) -> tuple[list[SimpleNamespace], None]:
        return (
            [SimpleNamespace(payload=payload) for payload in self.payloads],
            None,
        )


def test_direct_arabic_question_returns_grounded_answer_and_contract_keys() -> None:
    question = "ما هي المدة التي يجب فيها أداء الأجر؟"
    text = "يجب على المشغل أداء الأجر في أجل لا يتجاوز ثمانية أيام."
    chunk = _chunk("wage-363", text=text)
    llm = _ScriptedLLM(
        analysis=QueryAnalysis(language="ar", translated_query_ar=question),
        generated=GeneratedAnswer(
            supporting_quotes=[text],
            answer="يجب أداء الأجر داخل الأجل المحدد قانوناً.",
            used_articles=["363"],
            evidence_status="sufficient",
            confidence_score=0.99,
        ),
    )
    retriever = _StaticRetriever([chunk])

    response = _rag(retriever, llm).answer(question)

    assert set(response) == ANSWER_KEYS
    assert response["language"] == "ar"
    assert response["citations"][0]["article_number"] == "363"
    assert text in response["official_arabic_excerpt"]
    assert "المواد المرجعية" in response["answer"]
    assert 0.0 < response["confidence_score"] < 0.95
    assert response["confidence_score"] != 0.99
    assert retriever.queries[0][0] == question


def test_graph_logs_individual_node_timings(caplog: pytest.LogCaptureFixture) -> None:
    question = "ما هي المدة التي يجب فيها أداء الأجر؟"
    text = "يجب على المشغل أداء الأجر في أجل لا يتجاوز ثمانية أيام."
    chunk = _chunk("wage-363", text=text)
    llm = _ScriptedLLM(
        analysis=QueryAnalysis(language="ar", translated_query_ar=question),
        generated=GeneratedAnswer(
            supporting_quotes=[text],
            answer="يجب أداء الأجر داخل الأجل المحدد قانوناً.",
            used_articles=["363"],
            evidence_status="sufficient",
        ),
    )

    with caplog.at_level(logging.INFO, logger="src.rag.graph"):
        response = _rag(_StaticRetriever([chunk]), llm).answer(question)

    assert response["latency_ms"] >= 0
    assert "RAG node timings" in caplog.text
    for node in (
        "analyze_query",
        "retrieve",
        "grade_documents",
        "generate_answer",
    ):
        assert node in caplog.text


def test_arabic_semantic_question_uses_all_retrieved_article_parts() -> None:
    question = "كيف يحمي القانون الأجير عند التأخر في أداء الأجر؟"
    first_text = "يجب على المشغل أداء الأجر في الآجال المحددة."
    second_text = "يترتب عن التأخر في الأداء ما يقرره القانون من آثار."
    chunks = [
        _chunk("wage-1", text=first_text, chunk_part=1, chunk_total=2),
        _chunk(
            "wage-2",
            text=second_text,
            chunk_part=2,
            chunk_total=2,
            source_start=200,
        ),
    ]
    llm = _ScriptedLLM(
        analysis=QueryAnalysis(language="ar", translated_query_ar=question),
        generated=GeneratedAnswer(
            supporting_quotes=[first_text, second_text],
            answer="يحمي القانون الأجير عبر إلزام المشغل بالأداء في الأجل المحدد.",
            used_articles=["363"],
            evidence_status="sufficient",
        ),
    )

    response = _rag(_StaticRetriever(chunks), llm).answer(question)

    citation = response["citations"][0]
    assert citation["chunk_ids"] == ["wage-1", "wage-2"]
    assert citation["chunk_parts"] == [1, 2]
    assert first_text in response["official_arabic_excerpt"]
    assert second_text in response["official_arabic_excerpt"]
    assert response["confidence_score"] > 0.6


def test_french_question_answers_from_arabic_provision() -> None:
    question = "Quel est le délai de paiement du salaire ?"
    text = "يجب على المشغل أداء الأجر في أجل لا يتجاوز ثمانية أيام."
    llm = _ScriptedLLM(
        analysis=QueryAnalysis(
            language="fr",
            translated_query_ar="ما هي مدة أداء الأجر؟",
        ),
        generated=GeneratedAnswer(
            supporting_quotes=[text],
            answer=(
                "L'article 363 du Code du travail impose le paiement du "
                "salaire dans le délai légal."
            ),
            used_articles=["363"],
            evidence_status="sufficient",
        ),
    )
    retriever = _StaticRetriever([_chunk("wage-363", text=text)])

    response = _rag(retriever, llm).answer(question)

    assert response["language"] == "fr"
    assert "L'article 363" in response["answer"]
    assert TRADUCTION_DISCLAIMER in response["answer"]
    assert TRADUCTION_DISCLAIMER_EN not in response["answer"]
    assert retriever.queries[0][0] == "ما هي مدة أداء الأجر؟"
    assert response["citations"][0]["article_number"] == "363"


def test_english_question_answers_from_arabic_provision() -> None:
    question = "What is the deadline for paying wages?"
    text = "يجب على المشغل أداء الأجر في أجل لا يتجاوز ثمانية أيام."
    llm = _ScriptedLLM(
        analysis=QueryAnalysis(
            language="en",
            translated_query_ar="ما هي مدة أداء الأجر؟",
        ),
        generated=GeneratedAnswer(
            supporting_quotes=[text],
            answer=(
                "Article 363 of the Labour Code requires the employer to pay "
                "wages within the statutory deadline."
            ),
            used_articles=["363"],
            evidence_status="sufficient",
        ),
    )
    retriever = _StaticRetriever([_chunk("wage-363", text=text)])

    response = _rag(retriever, llm).answer(question)

    assert response["language"] == "en"
    assert "Article 363" in response["answer"]
    assert TRADUCTION_DISCLAIMER_EN in response["answer"]
    assert TRADUCTION_DISCLAIMER not in response["answer"]
    assert retriever.queries[0][0] == "ما هي مدة أداء الأجر؟"
    assert response["citations"][0]["citation_label"] == "المادة 363"


def test_darija_query_is_answered_in_darija() -> None:
    question = "شنو هي المدة ديال أداء الأجرة عند المشغل؟"
    text = "يجب على المشغل أداء الأجر في أجل لا يتجاوز ثمانية أيام."
    assert detect_darija(question)
    llm = _ScriptedLLM(
        # The analyzer mislabels it as MSA; explicit Darija must win.
        analysis=QueryAnalysis(language="ar", translated_query_ar=question),
        generated=GeneratedAnswer(
            supporting_quotes=[text],
            answer=(
                "المشغل خاصو يؤدي الأجرة فالمدة اللي كيحددها القانون "
                "(المادة 363)."
            ),
            used_articles=["363"],
            evidence_status="sufficient",
        ),
    )

    response = _rag(_StaticRetriever([_chunk("wage-363", text=text)]), llm).answer(
        question
    )

    assert response["language"] == "darija"
    assert "(المادة 363)" in response["answer"]
    assert TRADUCTION_DISCLAIMER not in response["answer"]
    assert TRADUCTION_DISCLAIMER_EN not in response["answer"]
    assert response["citations"][0]["article_number"] == "363"


def test_general_rule_and_exception_are_both_preserved() -> None:
    general = "لا يجوز لمؤسسة الائتمان إفشاء المعلومات التي بحوزتها."
    exception = "غير أنه يجوز لها الإفشاء في الحالات التي يسمح بها القانون."
    chunks = [
        _chunk(
            "credit-44-1",
            article_number="44",
            text=general,
            chunk_part=1,
            chunk_total=2,
            parent_node_id="node-44",
        ),
        _chunk(
            "credit-44-2",
            article_number="44",
            text=exception,
            chunk_part=2,
            chunk_total=2,
            parent_node_id="node-44",
            source_start=200,
        ),
    ]
    llm = _ScriptedLLM(
        generated=GeneratedAnswer(
            supporting_quotes=[general, exception],
            answer=(
                "تقرر المادة 44 مبدأ عدم الإفشاء، غير أنه يجوز الإفشاء في "
                "الحالات التي يسمح بها القانون."
            ),
            used_articles=["44"],
            evidence_status="sufficient",
        )
    )
    rag = _rag(_StaticRetriever(chunks), llm)

    response = rag._generate_answer(
        {
            "question": "ما هي حدود الإفشاء البنكي؟",
            "language": "ar",
            "relevant": True,
            "evidence_status": "sufficient",
            "chunks": chunks,
        }
    )

    assert general in response["official_arabic_excerpt"]
    assert exception in response["official_arabic_excerpt"]
    assert "غير أنه" in response["answer"]
    assert response["citations"][0]["chunk_ids"] == [
        "credit-44-1",
        "credit-44-2",
    ]

    prompt = answer_system("ar")
    assert "غير أن" in prompt
    assert "exception" in prompt.casefold()
    assert "amendment" in prompt.casefold()
    assert "Never use outside legal knowledge" in prompt
    grader_prompt = grader_system()
    for status in (
        "sufficient",
        "incomplete",
        "no_match",
        "outside_corpus",
        "false_premise",
        "ambiguous",
    ):
        assert status in grader_prompt


def test_banking_article_180_expansion_reconstructs_full_provision() -> None:
    payloads = _article_180_payloads()
    assert len(payloads) == 10
    seed = RetrievedChunk.from_payload(
        payloads[2],
        retrieval_score=0.9,
        rerank_score=1.0,
    )

    expanded = expand_provision_context(
        _ScrollClient(payloads),  # type: ignore[arg-type]
        "moroccan_law_qalam_e5_small_v1",
        [seed],
        max_chunks=20,
        fetch_limit=64,
    )

    assert [chunk.chunk_part for chunk in expanded] == list(range(1, 11))
    assert len({chunk.parent_node_id for chunk in expanded}) == 1
    assert all(chunk.pages == (77, 78) for chunk in expanded)
    assert expanded[2].rerank_score == 1.0
    assert "بالرغم من أحكام الفقرة السابقة" in expanded[2].text
    assert "وكالات التنقيط" in expanded[2].text
    assert all(
        expanded[part].text.startswith(str(part - 2) + ".")
        for part in range(3, 8)
    )
    assert "كلما سمح بذلك الأشخاص" in expanded[8].text
    assert "المحافظة على سريتها" in expanded[9].text

    quote_exception = expanded[2].text
    quote_safeguard = expanded[9].text
    question = "ما هي شروط إفشاء المعلومات لوكالات التنقيط؟"
    llm = _ScriptedLLM(
        analysis=QueryAnalysis(
            language="ar",
            translated_query_ar=question,
        ),
        generated=GeneratedAnswer(
            supporting_quotes=[quote_exception, quote_safeguard],
            answer=(
                "تنص المادة 180 على أنه، بالرغم من مبدأ كتمان السر المهني، "
                "يجوز لمؤسسات الائتمان موافاة وكالات التنقيط بالمعلومات "
                "الضرورية، ويجب على المتلقين المحافظة على سريتها."
            ),
            used_articles=["180"],
            evidence_status="sufficient",
        ),
    )
    retriever = _StaticRetriever([seed], expanded=expanded)

    response = _rag(retriever, llm).answer(question)

    citation = response["citations"][0]
    assert citation["article_number"] == "180"
    assert citation["chunk_ids"] == [
        chunk.chunk_id for chunk in expanded
    ]
    assert citation["chunk_parts"] == list(range(1, 11))
    assert citation["page_start"] == 77
    assert citation["page_end"] == 78
    assert response["official_arabic_excerpt"] == "\n\n".join(
        chunk.text for chunk in expanded
    )
    assert response["confidence_score"] > 0.7
    assert retriever.expand_calls == 1


def test_article_180_blanket_exemption_wording_is_clarified() -> None:
    text = (
        "بالرغم من أحكام الفقرة السابقة، يجوز لمؤسسات الائتمان موافاة وكالات "
        "التنقيط بالمعلومات التي تخضع لكتمان السر المهني والتي تحتاجها "
        "لمتطلبات عملها في التنقيط."
    )
    quote = "يجوز لمؤسسات الائتمان موافاة وكالات التنقيط بالمعلومات"
    chunk = _chunk(
        "bank-180",
        article_number="180",
        text=text,
        law_name_ar="قانون البنوك",
    )
    llm = _ScriptedLLM(
        analysis=QueryAnalysis(
            language="en",
            translated_query_ar="هل تعفي المادة 180 مؤسسات الائتمان من السر البنكي؟",
        ),
        generated=GeneratedAnswer(
            supporting_quotes=[quote],
            answer="Article 180 exempts credit institutions from banking secrecy.",
            used_articles=["180"],
            evidence_status="sufficient",
        ),
    )

    response = _rag(_StaticRetriever([chunk]), llm).answer(
        "Does Article 180 exempt credit institutions from banking secrecy?"
    )

    assert response["language"] == "en"
    assert ARTICLE_180_CLARIFICATIONS["en"] in response["answer"]
    assert "does not create a blanket exemption" in response["answer"]
    assert "confidential" in response["answer"]
    assert TRADUCTION_DISCLAIMER_EN in response["answer"]

    prompt = answer_system("en")
    assert "Article 180" in prompt
    assert "blanket exemption" in prompt
    assert "confidential" in prompt


def test_article_180_limited_disclosure_is_not_rewritten() -> None:
    text = (
        "بالرغم من أحكام الفقرة السابقة، يجوز لمؤسسات الائتمان موافاة وكالات "
        "التنقيط بالمعلومات التي تخضع لكتمان السر المهني."
    )
    quote = "يجوز لمؤسسات الائتمان موافاة وكالات التنقيط بالمعلومات"
    chunk = _chunk(
        "bank-180",
        article_number="180",
        text=text,
        law_name_ar="قانون البنوك",
    )
    llm = _ScriptedLLM(
        analysis=QueryAnalysis(
            language="en",
            translated_query_ar="ما نطاق إفشاء المعلومات بموجب المادة 180؟",
        ),
        generated=GeneratedAnswer(
            supporting_quotes=[quote],
            answer=(
                "Article 180 does not exempt credit institutions from banking "
                "secrecy. It permits limited disclosure to credit-rating "
                "agencies for the operations listed in the article, and the "
                "recipients must keep the information confidential."
            ),
            used_articles=["180"],
            evidence_status="sufficient",
        ),
    )

    response = _rag(_StaticRetriever([chunk]), llm).answer(
        "What does Article 180 permit?"
    )

    assert ARTICLE_180_CLARIFICATIONS["en"] not in response["answer"]
    assert response["answer"].startswith("Article 180 does not exempt")


def test_original_provision_and_amendment_are_cited_separately() -> None:
    original = "المادة 389: يحدد النص الأصلي آثار عقد الشغل."
    amendment = "المادة 389: يضيف نص التعديل حكماً جديداً."
    chunks = [
        _chunk(
            "article-389-main",
            article_number="389",
            text=original,
            source_start=100,
        ),
        _chunk(
            "article-389-amendment",
            article_number="389",
            text=amendment,
            scope="amendment",
            amending_law="49.15",
            amending_article="2",
            target_law="65.99",
            target_article="389",
            source_start=400,
        ),
    ]
    llm = _ScriptedLLM(
        generated=GeneratedAnswer(
            supporting_quotes=[original, amendment],
            answer=(
                "تنص المادة 389 الأصلية على آثار عقد الشغل، بينما يضيف "
                "نص التعديل حكماً جديداً."
            ),
            used_articles=["389"],
            evidence_status="sufficient",
        )
    )

    response = _rag(_StaticRetriever(chunks), llm)._generate_answer(
        {
            "question": "ما الفرق بين المادة 389 الأصلية وتعديلها؟",
            "language": "ar",
            "relevant": True,
            "evidence_status": "sufficient",
            "chunks": chunks,
        }
    )

    assert [citation["provision_scope"] for citation in response["citations"]] == [
        "main",
        "amendment",
    ]
    assert response["citations"][0]["chunk_ids"] == ["article-389-main"]
    assert response["citations"][1]["chunk_ids"] == ["article-389-amendment"]
    assert response["citations"][1]["amending_law"] == "49.15"
    assert response["citations"][1]["amending_article"] == "2"
    assert response["citations"][1]["target_article"] == "389"
    assert response["official_arabic_excerpt"] == (
        f"{original}\n\n---\n\n{amendment}"
    )


def test_null_article_chunks_are_cited_by_document_and_page_only() -> None:
    first_text = "يعتبر راشدا كل شخص بلغ سن الرشد."
    second_text = "تحدد جميع الآجال المنصوص عليها في هذا القانون."
    chunks = [
        _chunk(
            "commerce-p6-a",
            article_number="",
            source_file="commerce.pdf",
            law_name_ar="مدونة التجارة",
            pages=(6,),
            text=first_text,
            document_id="commerce-doc",
            parent_node_id="",
            source_start=10,
        ),
        _chunk(
            "commerce-p6-b",
            article_number="",
            source_file="commerce.pdf",
            law_name_ar="مدونة التجارة",
            pages=(6,),
            text=second_text,
            document_id="commerce-doc",
            parent_node_id="",
            source_start=20,
        ),
    ]
    llm = _ScriptedLLM(
        generated=GeneratedAnswer(
            supporting_quotes=[first_text],
            answer="يعتبر الشخص راشداً ببلوغه سن الرشد.",
            used_articles=["commerce.pdf، صفحة 6"],
            evidence_status="sufficient",
        )
    )

    response = _rag(_StaticRetriever(chunks), llm)._generate_answer(
        {
            "question": "ما هو سن الرشد التجاري؟",
            "language": "ar",
            "relevant": True,
            "evidence_status": "sufficient",
            "chunks": chunks,
        }
    )

    assert len(response["citations"]) == 2
    for citation in response["citations"]:
        assert citation["article_number"] is None
        assert citation["citation_label"] == "commerce.pdf، صفحة 6"
        assert "المادة" not in citation["citation_label"]
    assert response["official_arabic_excerpt"] == (
        f"{first_text}\n\n---\n\n{second_text}"
    )

    by_chunk_id = MoroccanLawRAG._cited_groups(["commerce-p6-b"], chunks)
    assert [[chunk.chunk_id for chunk in group] for group in by_chunk_id] == [
        ["commerce-p6-b"]
    ]


def test_unanswerable_and_outside_corpus_questions_abstain() -> None:
    no_match_rag = _rag(
        _StaticRetriever([]),
        _ScriptedLLM(
            analysis=QueryAnalysis(
                language="ar", translated_query_ar="سؤال بلا مقتضى"
            ),
            grade=GradeResult(
                relevant=False,
                evidence_status="no_match",
                reason="No relevant provision.",
            ),
        ),
    )
    no_match = no_match_rag.answer("ما هي عقوبة جريمة غير موجودة في النصوص؟")

    assert no_match["answer"] == fallback_answer("ar", "no_match")
    assert no_match["citations"] == []
    assert no_match["confidence_score"] == 0.0
    assert no_match["official_arabic_excerpt"] == ""

    labour_chunk = _chunk("labour-363", text="نص قانون الشغل.")
    outside_llm = _ScriptedLLM(
        analysis=QueryAnalysis(
            language="ar", translated_query_ar="عقوبة السرقة في القانون الجنائي"
        ),
        grade=GradeResult(
            relevant=False,
            evidence_status="outside_corpus",
            reason="The Penal Code is not indexed.",
        ),
    )
    outside = _rag(_StaticRetriever([labour_chunk]), outside_llm).answer(
        "ما هي عقوبة السرقة في القانون الجنائي؟"
    )

    assert outside["answer"] == fallback_answer("ar", "outside_corpus")
    assert outside["citations"] == []
    assert GeneratedAnswer not in outside_llm.calls


def test_false_premise_is_not_adopted() -> None:
    chunk = _chunk("wage-363", text="يجب على المشغل أداء الأجر.")
    llm = _ScriptedLLM(
        analysis=QueryAnalysis(
            language="ar",
            translated_query_ar="هل يمنع القانون كل خصم من الأجر؟",
        ),
        grade=GradeResult(
            relevant=False,
            evidence_status="false_premise",
            reason="The premise is not established by the text.",
        ),
    )

    response = _rag(_StaticRetriever([chunk]), llm).answer(
        "هل يمنع القانون كل خصم من الأجر دون استثناء؟"
    )

    assert response["answer"] == fallback_answer("ar", "false_premise")
    assert response["citations"] == []
    assert response["confidence_score"] == 0.0
    assert GeneratedAnswer not in llm.calls


def test_unsupported_citations_quotes_and_inline_articles_fail_closed() -> None:
    text = "يجب على المشغل أداء الأجر في أجل لا يتجاوز ثمانية أيام."
    chunk = _chunk("wage-363", text=text)
    base_state = {
        "question": "ما هي مدة أداء الأجر؟",
        "language": "ar",
        "relevant": True,
        "evidence_status": "sufficient",
        "chunks": [chunk],
    }

    def generate(generated: GeneratedAnswer) -> dict[str, Any]:
        return _rag(_StaticRetriever([chunk]), _ScriptedLLM(generated=generated))._generate_answer(
            base_state
        )

    unknown_article = generate(
        GeneratedAnswer(
            supporting_quotes=[text],
            answer="تنص المادة 999 على ذلك.",
            used_articles=["999"],
            evidence_status="sufficient",
        )
    )
    ungrounded_quote = generate(
        GeneratedAnswer(
            supporting_quotes=["هذا نص غير موجود في المقتضى."],
            answer="يجب أداء الأجر.",
            used_articles=["363"],
            evidence_status="sufficient",
        )
    )
    invented_inline = generate(
        GeneratedAnswer(
            supporting_quotes=[text],
            answer="تنص المادة 999 على وجوب الأداء.",
            used_articles=["363"],
            evidence_status="sufficient",
        )
    )
    mixed_unresolved = generate(
        GeneratedAnswer(
            supporting_quotes=[text],
            answer="يجب أداء الأجر.",
            used_articles=["363", "999"],
            evidence_status="sufficient",
        )
    )
    malformed = _rag(
        _StaticRetriever([chunk]),
        _ScriptedLLM(fail_on=GeneratedAnswer),
    )._generate_answer(base_state)

    for response in (
        unknown_article,
        ungrounded_quote,
        invented_inline,
        mixed_unresolved,
        malformed,
    ):
        assert response["answer"] == fallback_answer("ar", "incomplete")
        assert response["evidence_status"] == "incomplete"
        assert response["citations"] == []
        assert response["official_arabic_excerpt"] == ""
        assert response["confidence_score"] == 0.0


def test_official_arabic_excerpt_is_preserved_byte_for_byte() -> None:
    text = "\x07المادة 44: يُجب على الوكالات كتمان السر المهني."
    quote = "يُجب على الوكالات كتمان السر المهني."
    chunk = _chunk("credit-44", article_number="44", text=text)
    llm = _ScriptedLLM(
        generated=GeneratedAnswer(
            supporting_quotes=[quote],
            answer="يجب على الوكالات كتمان السر المهني.",
            used_articles=["44"],
            evidence_status="sufficient",
        )
    )

    response = _rag(_StaticRetriever([chunk]), llm)._generate_answer(
        {
            "question": "ما هو واجب الوكالات تجاه السر المهني؟",
            "language": "ar",
            "relevant": True,
            "evidence_status": "sufficient",
            "chunks": [chunk],
        }
    )

    assert response["official_arabic_excerpt"] == text
    assert response["official_arabic_excerpt"].encode("utf-8") == text.encode(
        "utf-8"
    )
    assert response["citations"][0]["citation_label"] == "المادة 44"


def test_incomplete_evidence_is_explicit_and_confidence_is_capped() -> None:
    general = "لا يجوز لمؤسسة الائتمان إفشاء المعلومات التي بحوزتها."
    chunk = _chunk(
        "credit-44-1",
        article_number="44",
        text=general,
        chunk_part=1,
        chunk_total=2,
        parent_node_id="node-44",
    )
    llm = _ScriptedLLM(
        generated=GeneratedAnswer(
            supporting_quotes=[general],
            answer="تنص المادة 44 على مبدأ عدم الإفشاء.",
            used_articles=["44"],
            evidence_status="sufficient",
        )
    )

    response = _rag(_StaticRetriever([chunk]), llm)._generate_answer(
        {
            "question": "ما هي استثناءات الإفشاء البنكي؟",
            "language": "ar",
            "relevant": True,
            "evidence_status": "incomplete",
            "chunks": [chunk],
        }
    )

    assert INSUFFICIENCY_NOTES["ar"] in response["answer"]
    assert response["evidence_status"] == "incomplete"
    assert response["confidence_score"] <= 0.6
    assert response["citations"][0]["chunk_ids"] == ["credit-44-1"]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("واش كاين شي قانون كيحمي الأجير؟", True),
        ("ما هي أحكام قانون الشغل؟", False),
    ],
)
def test_darija_detection_requires_explicit_markers(
    question: str, expected: bool
) -> None:
    assert detect_darija(question) is expected


def test_answer_cache_returns_copied_grounded_response_without_llm_calls() -> None:
    question = "ما هي المدة التي يجب فيها أداء الأجر؟"
    text = "يجب على المشغل أداء الأجر في أجل لا يتجاوز ثمانية أيام."
    retriever = _StaticRetriever([_chunk("wage-363", text=text)])
    llm = _ScriptedLLM(generated=_grounded_answer(text))
    rag = _rag(retriever, llm)

    first = rag.answer(question)
    calls_after_first = len(llm.calls)
    queries_after_first = len(retriever.queries)

    second = rag.answer(question)

    assert len(llm.calls) == calls_after_first
    assert len(retriever.queries) == queries_after_first
    assert set(second) == ANSWER_KEYS
    for key in ANSWER_KEYS - {"latency_ms"}:
        assert second[key] == first[key]

    second["citations"].clear()
    third = rag.answer(question)
    assert third["citations"] == first["citations"]
    assert len(llm.calls) == calls_after_first


def test_answer_cache_key_normalizes_question_and_separates_perspective() -> None:
    question = "ما هي المدة التي يجب فيها أداء الأجر؟"
    normalized_variant = (
        "  مَا هِيَ   الْمُدَّةُ الَّتِي يَجِبُ فِيهَا أَدَاءُ الْأَجْرِ؟  "
    )
    text = "يجب على المشغل أداء الأجر في أجل لا يتجاوز ثمانية أيام."
    retriever = _StaticRetriever([_chunk("wage-363", text=text)])
    llm = _ScriptedLLM(generated=_grounded_answer(text))
    rag = _rag(retriever, llm)

    first = rag.answer(question)
    variant = rag.answer(normalized_variant)

    assert variant["answer"] == first["answer"]
    assert len(llm.calls) == 2
    assert len(retriever.queries) == 1

    employee = rag.answer(question, user_perspective="employee")
    assert len(llm.calls) == 4
    rag.answer(question, user_perspective="employer")
    assert len(llm.calls) == 6
    repeated = rag.answer(question, user_perspective="  EMPLOYEE  ")
    assert len(llm.calls) == 6
    assert repeated["answer"] == employee["answer"]


def test_answer_cache_key_includes_qdrant_collection() -> None:
    question = "ما هي المدة التي يجب فيها أداء الأجر؟"
    text = "يجب على المشغل أداء الأجر في أجل لا يتجاوز ثمانية أيام."
    settings = SimpleNamespace(qdrant_collection="collection_a")
    retriever = _StaticRetriever([_chunk("wage-363", text=text)])
    llm = _ScriptedLLM(generated=_grounded_answer(text))
    rag = _rag(retriever, llm, settings=settings)

    rag.answer(question)
    assert len(llm.calls) == 2

    settings.qdrant_collection = "collection_b"
    rag.answer(question)
    assert len(llm.calls) == 4

    settings.qdrant_collection = "collection_a"
    rag.answer(question)
    assert len(llm.calls) == 4
    assert len(retriever.queries) == 2


def test_answer_cache_skips_fallbacks_and_transient_failures() -> None:
    question = "ما هي المدة التي يجب فيها أداء الأجر؟"
    chunk = _chunk("wage-363", text="يجب على المشغل أداء الأجر.")
    no_match_llm = _ScriptedLLM(
        grade=GradeResult(
            relevant=False,
            evidence_status="no_match",
            reason="No relevant provision.",
        )
    )
    no_match_rag = _rag(_StaticRetriever([chunk]), no_match_llm)

    first = no_match_rag.answer(question)
    second = no_match_rag.answer(question)

    assert first["citations"] == []
    assert second["citations"] == []
    assert no_match_llm.calls == [GradeResult, GradeResult]

    failing_llm = _ScriptedLLM(fail_on=GeneratedAnswer)
    failing_rag = _rag(_StaticRetriever([chunk]), failing_llm)

    failed_first = failing_rag.answer(question)
    failed_second = failing_rag.answer(question)

    assert failed_first["citations"] == []
    assert failed_second["citations"] == []
    assert failing_llm.calls == [
        GradeResult,
        GeneratedAnswer,
        GradeResult,
        GeneratedAnswer,
    ]


def test_answer_cache_ttl_eviction_and_disabled() -> None:
    now = [100.0]
    cache = _AnswerCache(ttl_seconds=10, max_entries=2, clock=lambda: now[0])
    key_a = ("collection", "a", "")
    key_b = ("collection", "b", "")
    key_c = ("collection", "c", "")

    cache.put(key_a, {"answer": "a"})
    cache.put(key_b, {"answer": "b"})
    assert cache.get(key_a) == {"answer": "a"}
    cache.put(key_c, {"answer": "c"})

    assert cache.get(key_b) is None
    assert cache.get(key_a) == {"answer": "a"}
    assert cache.get(key_c) == {"answer": "c"}

    now[0] += 10.0
    assert cache.get(key_a) is None

    disabled = _AnswerCache(ttl_seconds=0, max_entries=2, clock=lambda: now[0])
    disabled.put(key_a, {"answer": "never"})
    assert disabled.get(key_a) is None


def test_answer_cache_reads_ttl_setting_and_disables_when_zero() -> None:
    question = "ما هي المدة التي يجب فيها أداء الأجر؟"
    text = "يجب على المشغل أداء الأجر في أجل لا يتجاوز ثمانية أيام."
    chunk = _chunk("wage-363", text=text)

    disabled_llm = _ScriptedLLM(generated=_grounded_answer(text))
    disabled_rag = _rag(
        _StaticRetriever([chunk]),
        disabled_llm,
        settings=SimpleNamespace(rag_answer_cache_ttl_seconds=0),
    )
    disabled_rag.answer(question)
    disabled_rag.answer(question)
    assert len(disabled_llm.calls) == 4

    now = [1000.0]
    ttl_llm = _ScriptedLLM(generated=_grounded_answer(text))
    ttl_retriever = _StaticRetriever([chunk])
    ttl_rag = _rag(
        ttl_retriever,
        ttl_llm,
        settings=SimpleNamespace(rag_answer_cache_ttl_seconds=30),
    )
    ttl_rag._answer_cache._clock = lambda: now[0]

    ttl_rag.answer(question)
    assert len(ttl_llm.calls) == 2
    ttl_rag.answer(question)
    assert len(ttl_llm.calls) == 2

    now[0] += 30.0
    ttl_rag.answer(question)
    assert len(ttl_llm.calls) == 4
    assert len(ttl_retriever.queries) == 2
