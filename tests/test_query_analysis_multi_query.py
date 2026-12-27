"""Query-analyzer and multi-query retrieval integration tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import src.rag.graph as graph_module
from src.arabic_text import detect_darija
from src.rag.concept_graph import ConceptGraph, ConceptGraphEdge
from src.rag.concepts import (
    ConceptAlias,
    ConceptEntry,
    ConceptEvidence,
    ConceptRegistry,
)
from src.rag.graph import MoroccanLawRAG, QueryAnalysis
from src.rag.retriever import RetrievedChunk


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        text="المادة 53 تعادل مبلغ التعويض عن الفصل.",
        law_name_ar="مدونة الشغل",
        law_name_fr="Code du Travail",
        article_number="53",
        chapter=None,
        source_file="code_travail.pdf",
        chunk_part=1,
        chunk_total=1,
        retrieval_score=0.5,
        chunk_id="chunk-53",
        document_id="doc-hash",
        parent_node_id="node-53",
    )


def _settings(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "rag_enable_multi_query": True,
        "rag_enable_terminology_mapping": False,
        "rag_enable_concept_registry": False,
        "rag_enable_concept_graph": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class _AnalysisLLM:
    def __init__(self, analysis: QueryAnalysis) -> None:
        self.analysis = analysis
        self.calls = 0
        self.user_prompts: list[str] = []
        self.system_prompts: list[str] = []
        self.max_tokens: list[int] = []

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        response_model: type[Any],
        max_tokens: int,
    ) -> Any:
        assert response_model is QueryAnalysis
        self.calls += 1
        self.system_prompts.append(system)
        self.user_prompts.append(user)
        self.max_tokens.append(max_tokens)
        return self.analysis


class _MultiRetriever:
    def __init__(self) -> None:
        self.multi_calls: list[tuple[str, str | None, str | None, str | None]] = []
        self.calls: list[tuple[str, str | None, str | None]] = []
        self.expand_calls = 0

    def retrieve(
        self,
        query_ar: str,
        *,
        law_name: str | None = None,
        article_number: str | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append((query_ar, law_name, article_number))
        return [_chunk()]

    def retrieve_multi_query(
        self,
        query_ar: str,
        alternative_query_ar: str | None = None,
        *,
        law_name: str | None = None,
        article_number: str | None = None,
    ) -> list[RetrievedChunk]:
        self.multi_calls.append(
            (query_ar, alternative_query_ar, law_name, article_number)
        )
        return [_chunk()]

    def expand_provision_context(
        self, seeds: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        self.expand_calls += 1
        return list(seeds)


def test_query_analysis_keeps_structured_fields_and_user_perspective() -> None:
    analysis = QueryAnalysis(
        language="fr",
        translated_query_ar="ما هي مدة الإخطار؟",
        alternative_query_ar="ما هو أجل الإخطار القانوني؟",
        perspective="other",
        legal_issue="إنهاء عقد الشغل",
        actors=["أجير", "مشغل"],
        actions=["إنهاء العقد"],
        conditions_or_exceptions=["خطأ جسيم"],
        terminology=["أجل الإخطار"],
    )
    llm = _AnalysisLLM(analysis)
    rag = MoroccanLawRAG(
        settings=_settings(),  # type: ignore[arg-type]
        retriever=_MultiRetriever(),  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
    )

    update = rag._analyze_query(
        {
            "question": "Quel est le délai de préavis ?",
            "user_perspective": "employee",
        }
    )

    assert update["search_query_ar"] == "ما هي مدة الإخطار؟"
    assert update["alternative_query_ar"] == "ما هو أجل الإخطار القانوني؟"
    assert update["perspective"] == "employee"
    assert update["language"] == "fr"
    assert "alternative_query_ar" in llm.system_prompts[0]
    assert "conditions_or_exceptions" in llm.system_prompts[0]
    assert "<user_perspective>" in llm.user_prompts[0]
    assert "employee" in llm.user_prompts[0]


def test_retrieve_uses_alternative_query_and_terminology_mapping() -> None:
    retriever = _MultiRetriever()
    rag = MoroccanLawRAG(
        settings=_settings(  # type: ignore[arg-type]
            rag_enable_terminology_mapping=True
        ),
        retriever=retriever,  # type: ignore[arg-type]
        llm=_AnalysisLLM(  # type: ignore[arg-type]
            QueryAnalysis(language="ar", translated_query_ar="سؤال")
        ),
    )

    update = rag._retrieve(
        {
            "question": "Quel est le délai de préavis ?",
            "search_query_ar": "ما هي مدة الإخطار؟",
            "alternative_query_ar": "ما هو أجل الإخطار القانوني؟",
            "law_name": None,
            "article_number": None,
        }
    )

    assert len(retriever.multi_calls) == 1
    primary, alternative, law_name, article_number = retriever.multi_calls[0]
    assert primary == "ما هي مدة الإخطار؟ أجل الإخطار"
    assert alternative == "ما هو أجل الإخطار القانوني؟"
    assert law_name is None
    assert article_number is None
    assert retriever.calls == []
    assert update["chunks"][0].article_number == "53"
    assert retriever.expand_calls == 1


def test_retrieve_switch_disables_multi_query() -> None:
    retriever = _MultiRetriever()
    rag = MoroccanLawRAG(
        settings=_settings(rag_enable_multi_query=False),  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        llm=_AnalysisLLM(  # type: ignore[arg-type]
            QueryAnalysis(language="ar", translated_query_ar="سؤال")
        ),
    )

    rag._retrieve(
        {
            "question": "ما هو أجل الإخطار؟",
            "search_query_ar": "ما هو أجل الإخطار؟",
            "alternative_query_ar": "ما هي مدة الإخطار القانوني؟",
            "law_name": "مدونة الشغل",
            "article_number": None,
        }
    )

    assert retriever.multi_calls == []
    assert retriever.calls == [
        ("ما هو أجل الإخطار؟", "مدونة الشغل", None)
    ]


def test_arabic_question_fast_path_skips_analyzer_llm_when_multi_query_disabled() -> None:
    question = "ما هي المدة التي يجب فيها أداء الأجر حسب المادة 363 من مدونة الشغل؟"
    llm = _AnalysisLLM(
        QueryAnalysis(language="fr", translated_query_ar="غير مستخدم")
    )
    rag = MoroccanLawRAG(
        settings=_settings(rag_enable_multi_query=False),  # type: ignore[arg-type]
        retriever=_MultiRetriever(),  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
    )

    update = rag._analyze_query(
        {"question": question, "user_perspective": "employee"}
    )

    assert llm.calls == 0
    assert llm.system_prompts == []
    assert update["language"] == "ar"
    assert update["search_query_ar"] == question
    assert update["alternative_query_ar"] is None
    assert update["perspective"] == "employee"
    assert update["law_name"] == "مدونة الشغل"
    assert update["article_number"] == "363"


def test_darija_question_uses_compact_analyzer_prompt_when_multi_query_disabled() -> None:
    question = "شنو هي المدة ديال أداء الأجرة عند المشغل؟"
    assert detect_darija(question)
    llm = _AnalysisLLM(
        QueryAnalysis(language="darija", translated_query_ar=question)
    )
    rag = MoroccanLawRAG(
        settings=_settings(rag_enable_multi_query=False),  # type: ignore[arg-type]
        retriever=_MultiRetriever(),  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
    )

    update = rag._analyze_query({"question": question})

    assert llm.calls == 1
    assert llm.max_tokens == [400]
    system = llm.system_prompts[0]
    for key in (
        "language",
        "translated_query_ar",
        "law_name",
        "article_number",
        "perspective",
    ):
        assert f'"{key}"' in system
    for key in (
        "alternative_query_ar",
        "legal_issue",
        "actors",
        "actions",
        "conditions_or_exceptions",
        "terminology",
    ):
        assert f'"{key}"' not in system
    assert "Reformulate" not in system
    assert update["language"] == "darija"
    assert update["search_query_ar"] == question


def test_non_arabic_question_uses_compact_analyzer_prompt_when_multi_query_disabled() -> None:
    question = "Quel est le délai de paiement du salaire ?"
    llm = _AnalysisLLM(
        QueryAnalysis(
            language="fr",
            translated_query_ar="ما هي مدة أداء الأجر؟",
        )
    )
    rag = MoroccanLawRAG(
        settings=_settings(rag_enable_multi_query=False),  # type: ignore[arg-type]
        retriever=_MultiRetriever(),  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
    )

    update = rag._analyze_query({"question": question})

    assert llm.calls == 1
    assert llm.max_tokens == [400]
    assert '"alternative_query_ar"' not in llm.system_prompts[0]
    assert update["language"] == "fr"
    assert update["search_query_ar"] == "ما هي مدة أداء الأجر؟"
    assert update["alternative_query_ar"] is None


def test_multi_query_enabled_arabic_question_uses_full_analyzer_prompt() -> None:
    question = "ما هي المدة التي يجب فيها أداء الأجر؟"
    llm = _AnalysisLLM(
        QueryAnalysis(
            language="ar",
            translated_query_ar=question,
            alternative_query_ar="ما هو أجل أداء الأجر المنصوص عليه قانونا؟",
        )
    )
    rag = MoroccanLawRAG(
        settings=_settings(rag_enable_multi_query=True),  # type: ignore[arg-type]
        retriever=_MultiRetriever(),  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
    )

    update = rag._analyze_query({"question": question})

    assert llm.calls == 1
    assert llm.max_tokens == [900]
    system = llm.system_prompts[0]
    assert '"alternative_query_ar"' in system
    assert '"conditions_or_exceptions"' in system
    assert (
        update["alternative_query_ar"]
        == "ما هو أجل أداء الأجر المنصوص عليه قانونا؟"
    )
    assert update["language"] == "ar"


def test_retrieve_defaults_to_single_query_when_multi_query_setting_is_missing() -> None:
    retriever = _MultiRetriever()
    rag = MoroccanLawRAG(
        settings=SimpleNamespace(rag_enable_terminology_mapping=False),  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        llm=_AnalysisLLM(  # type: ignore[arg-type]
            QueryAnalysis(language="ar", translated_query_ar="سؤال")
        ),
    )

    rag._retrieve(
        {
            "question": "ما هو أجل الإخطار؟",
            "search_query_ar": "ما هو أجل الإخطار؟",
            "alternative_query_ar": "ما هي مدة الإخطار القانوني؟",
            "law_name": None,
            "article_number": None,
        }
    )

    assert retriever.multi_calls == []
    assert retriever.calls == [("ما هو أجل الإخطار؟", None, None)]


def _concept_registry(*entries: ConceptEntry) -> ConceptRegistry:
    return ConceptRegistry(
        schema_version=1,
        registry_version="test_registry",
        created="2026-12-27",
        entries=tuple(entries),
    )


def _concept_entry(
    concept_id: str,
    canonical_ar: str,
    aliases: tuple[tuple[str, str], ...],
    *,
    status: str = "approved",
    law: str = "code_commerce",
) -> ConceptEntry:
    return ConceptEntry(
        concept_id=concept_id,
        law=law,
        canonical_ar=canonical_ar,
        aliases=tuple(
            ConceptAlias(text=text, language=language)
            for text, language in aliases
        ),
        source_articles=("1",),
        evidence=(
            ConceptEvidence(
                chunk_id="chunk-1",
                article_number="1",
                matched_phrase=canonical_ar,
            ),
        ),
        status=status,
        decision={},
    )


def test_analyzer_concept_hints_are_opt_in_and_approved_only(
    monkeypatch: Any,
) -> None:
    registry = _concept_registry(
        _concept_entry("syndic", "السنديك", (("syndic", "fr"),)),
        _concept_entry(
            "conciliation",
            "مسطرة المصالحة",
            (("Conciliation", "fr"),),
            status="candidate",
        ),
    )
    monkeypatch.setattr(
        graph_module, "load_concept_registry", lambda: registry
    )
    analysis = QueryAnalysis(
        language="fr", translated_query_ar="من هو السنديك في هذه المسطرة؟"
    )
    question = "Qui est le syndic et quelle est la conciliation dans cette procédure ?"

    for flag, expected in ((False, False), (True, True)):
        llm = _AnalysisLLM(analysis)
        rag = MoroccanLawRAG(
            settings=_settings(  # type: ignore[arg-type]
                rag_enable_multi_query=True,
                rag_enable_concept_registry=flag,
            ),
            retriever=_MultiRetriever(),  # type: ignore[arg-type]
            llm=llm,  # type: ignore[arg-type]
        )

        rag._analyze_query({"question": question})

        system = llm.system_prompts[0]
        assert ("Approved corpus concept hints" in system) is expected
        assert ("- السنديك" in system) is expected
        assert "مسطرة المصالحة" not in system


def test_retrieve_appends_approved_concepts_after_terminology(
    monkeypatch: Any,
) -> None:
    registry = _concept_registry(
        _concept_entry(
            "syndic", "السنديك", (("préavis", "fr"),)
        ),
        _concept_entry(
            "conciliation",
            "مسطرة المصالحة",
            (("préavis", "fr"),),
            status="candidate",
        ),
    )
    monkeypatch.setattr(
        graph_module, "load_concept_registry", lambda: registry
    )
    retriever = _MultiRetriever()
    rag = MoroccanLawRAG(
        settings=_settings(  # type: ignore[arg-type]
            rag_enable_multi_query=True,
            rag_enable_terminology_mapping=True,
            rag_enable_concept_registry=True,
        ),
        retriever=retriever,  # type: ignore[arg-type]
        llm=_AnalysisLLM(  # type: ignore[arg-type]
            QueryAnalysis(language="fr", translated_query_ar="سؤال")
        ),
    )

    rag._retrieve(
        {
            "question": "Quel est le délai de préavis ?",
            "search_query_ar": "ما هي مدة الإخطار؟",
            "alternative_query_ar": "ما هو أجل الإخطار القانوني؟",
            "law_name": None,
            "article_number": None,
        }
    )

    assert len(retriever.multi_calls) == 1
    primary, alternative, _, _ = retriever.multi_calls[0]
    assert primary == "ما هي مدة الإخطار؟ أجل الإخطار السنديك"
    assert alternative == "ما هو أجل الإخطار القانوني؟"
    assert "مسطرة المصالحة" not in primary


def test_retrieve_concept_registry_off_never_loads_registry(
    monkeypatch: Any,
) -> None:
    def fail_load() -> Any:
        raise AssertionError("registry must not load when the switch is off")

    monkeypatch.setattr(graph_module, "load_concept_registry", fail_load)
    settings_cases = (
        _settings(
            rag_enable_multi_query=False,
            rag_enable_concept_registry=False,
        ),
        SimpleNamespace(rag_enable_terminology_mapping=False),
    )
    for settings in settings_cases:
        retriever = _MultiRetriever()
        rag = MoroccanLawRAG(
            settings=settings,  # type: ignore[arg-type]
            retriever=retriever,  # type: ignore[arg-type]
            llm=_AnalysisLLM(  # type: ignore[arg-type]
                QueryAnalysis(language="ar", translated_query_ar="سؤال")
            ),
        )
        rag._retrieve(
            {
                "question": "Qui est le syndic ?",
                "search_query_ar": "من هو المسؤول؟",
                "alternative_query_ar": None,
                "law_name": None,
                "article_number": None,
            }
        )
        assert retriever.calls == [("من هو المسؤول؟", None, None)]


def test_retrieve_scoped_concepts_skip_duplicates_and_survive_failure(
    monkeypatch: Any,
) -> None:
    registry = _concept_registry(
        _concept_entry("syndic", "السنديك", (("syndic", "fr"),))
    )
    monkeypatch.setattr(
        graph_module, "load_concept_registry", lambda: registry
    )
    retriever = _MultiRetriever()
    rag = MoroccanLawRAG(
        settings=_settings(  # type: ignore[arg-type]
            rag_enable_multi_query=False,
            rag_enable_concept_registry=True,
        ),
        retriever=retriever,  # type: ignore[arg-type]
        llm=_AnalysisLLM(  # type: ignore[arg-type]
            QueryAnalysis(language="fr", translated_query_ar="سؤال")
        ),
    )
    state = {
        "question": "Qui est le syndic ?",
        "search_query_ar": "من هو السنديك؟",
        "alternative_query_ar": None,
        "law_name": None,
        "article_number": None,
    }
    rag._retrieve(state)
    assert retriever.calls == [("من هو السنديك؟", None, None)]

    def fail_load() -> Any:
        raise RuntimeError("registry missing")

    monkeypatch.setattr(graph_module, "load_concept_registry", fail_load)
    state["search_query_ar"] = "من هو المسؤول القضائي؟"
    rag._retrieve(state)
    assert retriever.calls[-1] == ("من هو المسؤول القضائي؟", None, None)


def _concept_graph(*edges: ConceptGraphEdge) -> ConceptGraph:
    node_ids = []
    for edge in edges:
        if edge.source_concept_id not in node_ids:
            node_ids.append(edge.source_concept_id)
        if (
            edge.target_concept_id is not None
            and edge.target_concept_id not in node_ids
        ):
            node_ids.append(edge.target_concept_id)
    return ConceptGraph(
        schema_version=1,
        graph_version="test_graph",
        created="2026-12-27",
        source_registry_version="test_registry",
        nodes=tuple(node_ids),
        edges=tuple(edges),
    )


def _graph_edge(
    source: str,
    target: str | None,
    *,
    law: str = "code_commerce",
) -> ConceptGraphEdge:
    return ConceptGraphEdge(
        source_concept_id=source,
        target_concept_id=target,
        law=law,
        source_article="10",
        target_article="4",
        relation="explicit_article_reference",
        chunk_id="chunk-10",
        evidence_phrase="المادة 4",
    )


def test_retrieve_appends_approved_graph_neighbor_after_direct_concepts(
    monkeypatch: Any,
) -> None:
    receipt = _concept_entry("receipt", "وصل", (("reçu", "fr"),))
    principles = _concept_entry(
        "principles", "المبادئ العامة", (("principes", "fr"),)
    )
    registry = _concept_registry(receipt, principles)
    graph = _concept_graph(_graph_edge("receipt", "principles"))
    monkeypatch.setattr(
        graph_module, "load_concept_registry", lambda: registry
    )
    monkeypatch.setattr(graph_module, "load_concept_graph", lambda: graph)
    retriever = _MultiRetriever()
    rag = MoroccanLawRAG(
        settings=_settings(  # type: ignore[arg-type]
            rag_enable_multi_query=False,
            rag_enable_concept_registry=True,
            rag_enable_concept_graph=True,
        ),
        retriever=retriever,  # type: ignore[arg-type]
        llm=_AnalysisLLM(  # type: ignore[arg-type]
            QueryAnalysis(language="fr", translated_query_ar="سؤال")
        ),
    )

    rag._retrieve(
        {
            "question": "Quel est le reçu ?",
            "search_query_ar": "ما هي مدة الإخطار؟",
            "alternative_query_ar": None,
            "law_name": None,
            "article_number": None,
        }
    )

    assert retriever.calls == [
        ("ما هي مدة الإخطار؟ وصل المبادئ العامة", None, None)
    ]


def test_retrieve_graph_failure_keeps_direct_concept_expansion(
    monkeypatch: Any,
) -> None:
    receipt = _concept_entry("receipt", "وصل", (("reçu", "fr"),))
    registry = _concept_registry(receipt)
    monkeypatch.setattr(
        graph_module, "load_concept_registry", lambda: registry
    )

    def fail_graph() -> Any:
        raise RuntimeError("graph missing")

    monkeypatch.setattr(graph_module, "load_concept_graph", fail_graph)
    retriever = _MultiRetriever()
    rag = MoroccanLawRAG(
        settings=_settings(  # type: ignore[arg-type]
            rag_enable_multi_query=False,
            rag_enable_concept_registry=True,
            rag_enable_concept_graph=True,
        ),
        retriever=retriever,  # type: ignore[arg-type]
        llm=_AnalysisLLM(  # type: ignore[arg-type]
            QueryAnalysis(language="fr", translated_query_ar="سؤال")
        ),
    )

    rag._retrieve(
        {
            "question": "Quel est le reçu ?",
            "search_query_ar": "ما هي مدة الإخطار؟",
            "alternative_query_ar": None,
            "law_name": None,
            "article_number": None,
        }
    )

    assert retriever.calls == [("ما هي مدة الإخطار؟ وصل", None, None)]


def test_retrieve_graph_off_or_registry_off_never_loads_graph(
    monkeypatch: Any,
) -> None:
    receipt = _concept_entry("receipt", "وصل", (("reçu", "fr"),))
    registry = _concept_registry(receipt)
    monkeypatch.setattr(
        graph_module, "load_concept_registry", lambda: registry
    )
    graph_loads = 0

    def load_graph() -> Any:
        nonlocal graph_loads
        graph_loads += 1
        return _concept_graph()

    monkeypatch.setattr(graph_module, "load_concept_graph", load_graph)
    for concept_flag, graph_flag in ((True, False), (False, True)):
        retriever = _MultiRetriever()
        rag = MoroccanLawRAG(
            settings=_settings(  # type: ignore[arg-type]
                rag_enable_multi_query=False,
                rag_enable_concept_registry=concept_flag,
                rag_enable_concept_graph=graph_flag,
            ),
            retriever=retriever,  # type: ignore[arg-type]
            llm=_AnalysisLLM(  # type: ignore[arg-type]
                QueryAnalysis(language="fr", translated_query_ar="سؤال")
            ),
        )
        rag._retrieve(
            {
                "question": "Quel est le reçu ?",
                "search_query_ar": "ما هي مدة الإخطار؟",
                "alternative_query_ar": None,
                "law_name": None,
                "article_number": None,
            }
        )
        assert len(retriever.calls) == 1
    assert graph_loads == 0
