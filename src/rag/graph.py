"""Cross-lingual legal RAG graph with grounded generation and abstention."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import re
import sys
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Sequence
from functools import wraps
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, field_validator

from src.arabic_text import (
    contains_arabic,
    detect_darija,
    detect_language,
    normalize_arabic,
    normalize_article_key,
)
from src.catalog import find_law
from src.config import Settings, get_settings
from src.rag.concept_graph import (
    concept_graph_terms,
    load_concept_graph,
    traverse_concept_graph,
)
from src.rag.concepts import (
    concept_canonical_terms,
    load_concept_registry,
    match_concepts,
)
from src.rag.llm import (
    GroqLLM,
    GroqRateLimitError,
    GroqTimeoutError,
)
from src.rag.prompts import (
    ARTICLE_180_CLARIFICATIONS,
    CITATION_FOOTER,
    INSUFFICIENCY_NOTES,
    answer_system,
    answer_user,
    fallback_answer,
    format_excerpts,
    grader_system,
    grader_user,
    query_analyzer_system,
    query_analyzer_user,
    translation_disclaimer,
)
from src.rag.retriever import HybridRetriever, RetrievedChunk
from src.rag.terminology import expand_query_terminology
from src.rag.tracing import flush_tracing, observe, update_span

logger = logging.getLogger(__name__)

EvidenceStatus = Literal[
    "sufficient",
    "incomplete",
    "no_match",
    "outside_corpus",
    "false_premise",
    "ambiguous",
]
AnswerEvidenceStatus = Literal["sufficient", "incomplete", "insufficient"]
EvidenceStatuses = frozenset(
    {
        "sufficient",
        "incomplete",
        "no_match",
        "outside_corpus",
        "false_premise",
        "ambiguous",
    }
)

_ANSWER_ARTICLE_RE = re.compile(
    r"(?:الماد[ةه]|الفصل|\barticles?\b|\barts?\.)\s*"
    r"(?:n(?:[°ºo]\.?)?\s*)?"
    r"(?P<value>[0-9]{1,4}(?:\s*[-–]\s*[0-9]{1,3})?"
    r"(?:\s*(?:ال)?مكرر(?:ة)?|\s*\bbis\b)?)"
    r"(?![0-9])",
    re.IGNORECASE,
)
_EVIDENCE_CONTROLS = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069]"
)
_EVIDENCE_WHITESPACE = re.compile(r"\s+")
_ARTICLE_180_BLANKET_CLAIM = re.compile(
    r"(?:"
    r"\b(?:is|are|becomes?|remains?)\s+(?:exempt|free|released|relieved)\s+"
    r"(?:from|of)\s+(?:the\s+)?(?:banking|bank)\s+secrecy"
    r"|\b(?:exempts?|frees?|releases?|relieves?)\b[^.]{0,80}"
    r"\b(?:from|of)\s+(?:the\s+)?(?:banking|bank)\s+secrecy"
    r"|\b(?:creates?|constitutes?|provides?|grants?)\b[^.]{0,60}"
    r"\b(?:blanket\s+)?(?:exemption|waiver)\s+(?:from|of)\s+"
    r"(?:the\s+)?(?:banking|bank)\s+secrecy"
    r"|\bnot\s+(?:subject|bound)\s+to\s+(?:the\s+)?(?:banking|bank)\s+secrecy"
    r"|(?:exempt[ée]e?s?|dispens[ée]e?s?)\s+(?:du|de\s+la)\s+secret\s+bancaire"
    r"|d[ée]rogation\s+g[ée]n[ée]rale\s+(?:au|du)\s+secret\s+bancaire"
    r"|(?:ne\s+(?:sont|est)\s+pas\s+soumis[es]?\s+(?:au|à\s+la)\s+secret\s+bancaire)"
    r"|(?:تعفي|يعفي|تمنح|يمنح|تشكل|يشكل)\b[^.]{0,60}"
    r"(?:اعفاء|استثناء)\s+عام"
    r"|(?:تعفي|يعفي)\b[^.]{0,60}من\s+السر\s+البنكي"
    r"|لا\s+تخضع\s+لل?سر\s+البنكي"
    r")",
    re.IGNORECASE,
)
_NEGATION_TAIL = re.compile(
    r"(?:\b(?:not|never|no|without)\b|n'est\s+pas|ne\s+\w+\s+pas|"
    r"aucun(?:e)?|(?:^|\s)(?:لا|لم|ليس|ليست|ما|غير))\s*$",
    re.IGNORECASE,
)


class RAGState(TypedDict, total=False):
    question: str
    user_perspective: str | None
    language: str
    search_query_ar: str
    alternative_query_ar: str | None
    perspective: str | None
    law_name: str | None
    article_number: str | None
    chunks: list[RetrievedChunk]
    relevant: bool
    evidence_status: EvidenceStatus
    grade_reason: str
    answer: str
    official_arabic_excerpt: str
    citations: list[dict[str, Any]]
    confidence_score: float
    latency_ms: int
    started_at: float
    node_timings_ms: dict[str, int]


class QueryAnalysis(BaseModel):
    language: Literal["ar", "fr", "en", "darija"]
    translated_query_ar: str = Field(min_length=1)
    alternative_query_ar: str | None = None
    law_name: str | None = None
    article_number: str | None = None
    perspective: str | None = None
    legal_issue: str | None = None
    actors: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    conditions_or_exceptions: list[str] = Field(default_factory=list)
    terminology: list[str] = Field(default_factory=list)

    @field_validator(
        "alternative_query_ar",
        "perspective",
        "legal_issue",
        mode="before",
    )
    @classmethod
    def _normalize_optional_text(cls, value: object) -> str | None:
        if value is None:
            return None
        text = " ".join(str(value).split())
        return text or None

    @field_validator(
        "actors",
        "actions",
        "conditions_or_exceptions",
        "terminology",
        mode="before",
    )
    @classmethod
    def _normalize_short_lists(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            items = [value]
        elif isinstance(value, (list, tuple)):
            items = [str(item) for item in value]
        else:
            return []
        normalized: list[str] = []
        for item in items:
            text = " ".join(item.split())
            if text and text not in normalized:
                normalized.append(text)
            if len(normalized) == 5:
                break
        return normalized


class GradeResult(BaseModel):
    relevant: bool = False
    evidence_status: EvidenceStatus = "no_match"
    reason: str = ""

    @field_validator("evidence_status", mode="before")
    @classmethod
    def _normalize_evidence_status(cls, value: object) -> str:
        candidate = str(value or "").strip().casefold()
        return candidate if candidate in EvidenceStatuses else "no_match"


class GeneratedAnswer(BaseModel):
    supporting_quotes: list[str] = Field(default_factory=list)
    answer: str = Field(min_length=1)
    used_articles: list[str] = Field(default_factory=list)
    evidence_status: AnswerEvidenceStatus = "insufficient"
    confidence_score: float = 0.0

    @field_validator("evidence_status", mode="before")
    @classmethod
    def _normalize_evidence_status(cls, value: object) -> str:
        candidate = str(value or "").strip().casefold()
        if candidate in {"sufficient", "incomplete", "insufficient"}:
            return candidate
        return "insufficient"

    @field_validator("supporting_quotes", "used_articles", mode="before")
    @classmethod
    def _normalize_string_list(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value if str(item).strip()]
        return []

    @field_validator("confidence_score", mode="before")
    @classmethod
    def _clamp_confidence(cls, value: object) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        return min(1.0, max(0.0, number))


def _article_value(value: str | None) -> str | None:
    return normalize_article_key(value)


def _chunk_order(chunk: RetrievedChunk) -> tuple[int, int, str]:
    return (
        chunk.source_start if chunk.source_start is not None else 10**9,
        chunk.chunk_part,
        chunk.chunk_id,
    )


def _normalize_evidence(text: str) -> str:
    """Normalize for verbatim matching only; excerpts keep the original text."""
    text = unicodedata.normalize("NFKC", str(text))
    text = _EVIDENCE_CONTROLS.sub(" ", text)
    return _EVIDENCE_WHITESPACE.sub(" ", text).strip().casefold()


def _answer_article_values(answer: str) -> list[str]:
    values: list[str] = []
    for match in _ANSWER_ARTICLE_RE.finditer(normalize_arabic(answer)):
        value = normalize_article_key(match.group("value"))
        if value:
            values.append(value)
    return values


def _context_article_values(chunks: Sequence[RetrievedChunk]) -> set[str]:
    """Collect article identities present in metadata or excerpt text."""
    values: set[str] = set()
    for chunk in chunks:
        article_value = normalize_article_key(chunk.article_number)
        if article_value:
            values.add(article_value)
        values.update(_answer_article_values(chunk.text))
    return values


def _cache_text_key(value: str) -> str:
    return normalize_arabic(unicodedata.normalize("NFKC", value)).casefold()


class _AnswerCache:
    """Small thread-safe TTL + LRU cache for grounded final answers."""

    def __init__(
        self,
        *,
        ttl_seconds: float,
        max_entries: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = max(0.0, float(ttl_seconds))
        self._max_entries = max(1, int(max_entries))
        self._clock = clock
        self._entries: OrderedDict[
            tuple[str, str, str], tuple[float, dict[str, Any]]
        ] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self._ttl_seconds > 0

    def get(self, key: tuple[str, str, str]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if self._clock() >= expires_at:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return copy.deepcopy(value)

    def put(self, key: tuple[str, str, str], value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._entries[key] = (
                self._clock() + self._ttl_seconds,
                copy.deepcopy(value),
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)


class MoroccanLawRAG:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        retriever: HybridRetriever | None = None,
        llm: GroqLLM | None = None,
        raise_llm_errors: bool = False,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm = llm or GroqLLM(self._settings)
        self._retriever = retriever or HybridRetriever(self._settings)
        self._raise_llm_errors = raise_llm_errors
        self._answer_cache = _AnswerCache(
            ttl_seconds=getattr(
                self._settings, "rag_answer_cache_ttl_seconds", 600
            ),
            max_entries=getattr(
                self._settings, "rag_answer_cache_max_entries", 128
            ),
        )
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        graph = StateGraph(RAGState)
        graph.add_node(
            "analyze_query",
            self._timed_node("analyze_query", self._analyze_query),
        )
        graph.add_node("retrieve", self._timed_node("retrieve", self._retrieve))
        graph.add_node(
            "grade_documents",
            self._timed_node("grade_documents", self._grade_documents),
        )
        graph.add_node(
            "generate_answer",
            self._timed_node("generate_answer", self._generate_answer),
        )
        graph.add_edge(START, "analyze_query")
        graph.add_edge("analyze_query", "retrieve")
        graph.add_edge("retrieve", "grade_documents")
        graph.add_edge("grade_documents", "generate_answer")
        graph.add_edge("generate_answer", END)
        return graph.compile()

    def _timed_node(
        self,
        name: str,
        node: Callable[[RAGState], dict[str, Any]],
    ) -> Callable[[RAGState], dict[str, Any]]:
        @wraps(node)
        def timed(state: RAGState) -> dict[str, Any]:
            started_at = time.perf_counter()
            result = dict(node(state))
            timings = dict(state.get("node_timings_ms") or {})
            timings[name] = int((time.perf_counter() - started_at) * 1000)
            result["node_timings_ms"] = timings
            return result

        return timed

    @observe(name="moroccan-law-rag", as_type="chain", capture_output=False)
    def answer(
        self,
        question: str,
        *,
        user_perspective: str | None = None,
    ) -> dict[str, Any]:
        question = " ".join(question.split())
        if not 3 <= len(question) <= 1000:
            raise ValueError("Question length must be between 3 and 1000 characters.")
        started_at = time.perf_counter()

        cache_key = (
            str(getattr(self._settings, "qdrant_collection", "") or ""),
            _cache_text_key(question),
            _cache_text_key(user_perspective or ""),
        )
        cached = self._answer_cache.get(cache_key)
        if cached is not None:
            logger.info("RAG answer cache hit.")
            cached["latency_ms"] = int(
                (time.perf_counter() - started_at) * 1000
            )
            update_span(
                output=cached,
                metadata={
                    "confidence_score": cached["confidence_score"],
                    "citation_count": len(cached["citations"]),
                    "node_timings_ms": {},
                    "cache_hit": True,
                },
            )
            return cached

        initial_state: RAGState = {
            "question": question,
            "started_at": started_at,
        }
        if user_perspective:
            initial_state["user_perspective"] = user_perspective
        state: RAGState = self._graph.invoke(initial_state)
        node_timings = dict(state.get("node_timings_ms") or {})
        logger.info("RAG node timings (ms): %s", node_timings)
        response = {
            "answer": state.get("answer", ""),
            "official_arabic_excerpt": state.get("official_arabic_excerpt", ""),
            "citations": state.get("citations", []),
            "confidence_score": float(state.get("confidence_score", 0.0)),
            "latency_ms": int(state.get("latency_ms", 0)),
            "language": state.get("language", "en"),
        }
        if state.get("relevant") and response["citations"]:
            self._answer_cache.put(cache_key, response)
        update_span(
            output=response,
            metadata={
                "confidence_score": response["confidence_score"],
                "citation_count": len(response["citations"]),
                "node_timings_ms": node_timings,
                "cache_hit": False,
            },
        )
        return response

    @observe(
        name="query-analyzer",
        as_type="chain",
        capture_input=False,
        capture_output=False,
    )
    def _analyze_query(self, state: RAGState) -> dict[str, Any]:
        question = state["question"]
        user_perspective = state.get("user_perspective")
        multi_query_enabled = bool(
            getattr(self._settings, "rag_enable_multi_query", False)
        )
        concept_hints: list[str] = []
        if getattr(self._settings, "rag_enable_concept_registry", False):
            try:
                concept_matches = match_concepts(
                    question, load_concept_registry()
                )
                concept_hints = concept_canonical_terms(concept_matches)
            except Exception:
                logger.warning(
                    "Concept registry hints unavailable; continuing without them.",
                    exc_info=True,
                )
        deterministic = (
            not multi_query_enabled
            and contains_arabic(question)
            and not detect_darija(question)
        )
        if deterministic:
            analysis = QueryAnalysis(
                language="ar",
                translated_query_ar=question,
            )
        else:
            try:
                analysis = self._llm.complete_json(
                    system=query_analyzer_system(
                        include_reformulation=multi_query_enabled,
                        concept_hints=concept_hints,
                    ),
                    user=query_analyzer_user(
                        question, user_perspective=user_perspective
                    ),
                    response_model=QueryAnalysis,
                    max_tokens=900 if multi_query_enabled else 400,
                )
            except Exception as exc:
                if self._raise_llm_errors and isinstance(
                    exc, (GroqTimeoutError, GroqRateLimitError)
                ):
                    raise
                logger.warning(
                    "Query analyzer failed; using deterministic fallback.",
                    exc_info=True,
                )
                analysis = QueryAnalysis(
                    language=detect_language(question),
                    translated_query_ar=question,
                )
        analyzer_mode = "deterministic" if deterministic else "llm"

        language = analysis.language
        if detect_darija(question):
            language = "darija"
        elif contains_arabic(question):
            language = "ar"
        elif language in {"ar", "darija"}:
            # The analyzer sometimes labels short Latin-script questions as
            # Arabic; never answer a French/English question in Arabic.
            language = detect_language(question)

        search_query_ar = analysis.translated_query_ar.strip() or question
        if contains_arabic(question) and not contains_arabic(search_query_ar):
            logger.warning(
                "Analyzer produced a non-Arabic retrieval query for an Arabic "
                "question; using the original question."
            )
            search_query_ar = question
        elif language not in {"ar", "darija"} and not contains_arabic(
            search_query_ar
        ):
            logger.warning("Analyzer produced a non-Arabic retrieval query.")

        alternative_query_ar = (analysis.alternative_query_ar or "").strip()
        if not alternative_query_ar or alternative_query_ar == search_query_ar:
            alternative_query_ar = None
        elif not contains_arabic(alternative_query_ar):
            logger.warning(
                "Ignoring a non-Arabic alternative retrieval query."
            )
            alternative_query_ar = None

        perspective = user_perspective or analysis.perspective

        law = find_law(question)
        if law is None and analysis.law_name:
            law = find_law(analysis.law_name)
        law_name = law.law_name_ar if law is not None else None

        article_number = _article_value(question) or _article_value(
            analysis.article_number
        )

        update_span(
            input={"question": question},
            output={
                "language": language,
                "search_query_ar": search_query_ar,
                "alternative_query_ar": alternative_query_ar,
                "law_name": law_name,
                "article_number": article_number,
                "perspective": perspective,
                "legal_issue": analysis.legal_issue,
                "actors": analysis.actors,
                "actions": analysis.actions,
                "conditions_or_exceptions": analysis.conditions_or_exceptions,
                "terminology": analysis.terminology,
                "concept_hints": concept_hints,
            },
            metadata={"analyzer": analyzer_mode},
        )
        return {
            "language": language,
            "search_query_ar": search_query_ar,
            "alternative_query_ar": alternative_query_ar,
            "perspective": perspective,
            "law_name": law_name,
            "article_number": article_number,
        }

    @observe(
        name="retrieve-node",
        as_type="chain",
        capture_input=False,
        capture_output=False,
    )
    def _retrieve(self, state: RAGState) -> dict[str, Any]:
        base_query = state.get("search_query_ar") or state["question"]
        primary_query = base_query
        terminology_terms: list[str] = []
        if getattr(self._settings, "rag_enable_terminology_mapping", False):
            for source_text in (state["question"], base_query):
                _, matched_terms = expand_query_terminology(source_text)
                for term in matched_terms:
                    if term not in terminology_terms:
                        terminology_terms.append(term)
            normalized_primary = normalize_arabic(primary_query)
            additions = [
                term
                for term in terminology_terms
                if normalize_arabic(term) not in normalized_primary
            ]
            if additions:
                primary_query = f"{primary_query} {' '.join(additions)}"

        concept_ids: list[str] = []
        concept_terms: list[str] = []
        concept_additions: list[str] = []
        concept_matches: list[Any] = []
        concept_registry: Any = None
        if getattr(self._settings, "rag_enable_concept_registry", False):
            try:
                concept_registry = load_concept_registry()
                for source_text in (state.get("question", ""), base_query):
                    for match in match_concepts(
                        source_text, concept_registry
                    ):
                        concept_matches.append(match)
                        if match.concept_id not in concept_ids:
                            concept_ids.append(match.concept_id)
                concept_terms = concept_canonical_terms(concept_matches)
            except Exception:
                logger.warning(
                    "Concept registry expansion unavailable; keeping the "
                    "query without concept terms.",
                    exc_info=True,
                )
                concept_matches = []
                concept_registry = None
                concept_terms = []
            normalized_primary = normalize_arabic(primary_query)
            for term in concept_terms:
                normalized_term = normalize_arabic(term)
                if (
                    normalized_term
                    and normalized_term not in normalized_primary
                    and term not in concept_additions
                ):
                    concept_additions.append(term)
            if concept_additions:
                primary_query = (
                    f"{primary_query} {' '.join(concept_additions)}"
                )

        concept_graph_hops: list[dict[str, Any]] = []
        concept_graph_neighbor_terms: list[str] = []
        concept_graph_additions: list[str] = []
        if (
            getattr(self._settings, "rag_enable_concept_graph", False)
            and getattr(self._settings, "rag_enable_concept_registry", False)
            and concept_matches
            and concept_registry is not None
        ):
            try:
                graph = load_concept_graph()
                hops = traverse_concept_graph(
                    concept_matches,
                    registry=concept_registry,
                    graph=graph,
                )
                concept_graph_hops = [hop.summary() for hop in hops]
                concept_graph_neighbor_terms = concept_graph_terms(hops)
            except Exception:
                logger.warning(
                    "Concept graph traversal unavailable; keeping the query "
                    "without graph neighbor terms.",
                    exc_info=True,
                )
                concept_graph_hops = []
                concept_graph_neighbor_terms = []
            normalized_primary = normalize_arabic(primary_query)
            for term in concept_graph_neighbor_terms:
                normalized_term = normalize_arabic(term)
                if (
                    normalized_term
                    and normalized_term not in normalized_primary
                    and term not in concept_graph_additions
                ):
                    concept_graph_additions.append(term)
            if concept_graph_additions:
                primary_query = (
                    f"{primary_query} {' '.join(concept_graph_additions)}"
                )

        alternative_query = state.get("alternative_query_ar")
        seeds: list[RetrievedChunk] | None = None
        retrieve_multi = getattr(
            self._retriever, "retrieve_multi_query", None
        )
        if (
            alternative_query
            and getattr(self._settings, "rag_enable_multi_query", False)
            and callable(retrieve_multi)
        ):
            seeds = retrieve_multi(
                primary_query,
                alternative_query,
                law_name=state.get("law_name"),
                article_number=state.get("article_number"),
            )
        if seeds is None:
            seeds = self._retriever.retrieve(
                primary_query,
                law_name=state.get("law_name"),
                article_number=state.get("article_number"),
            )

        chunks = seeds
        expand = getattr(self._retriever, "expand_provision_context", None)
        if seeds and callable(expand):
            try:
                chunks = expand(seeds)
            except Exception:
                logger.warning(
                    "Provision context expansion failed; keeping retrieved seeds.",
                    exc_info=True,
                )
                chunks = seeds
        update_span(
            input={
                "query_ar": primary_query,
                "base_query_ar": base_query,
                "alternative_query_ar": alternative_query,
                "terminology_terms": terminology_terms,
                "concept_ids": concept_ids,
                "concept_terms": concept_terms,
                "concept_terms_added": concept_additions,
                "concept_graph_hops": concept_graph_hops,
                "concept_graph_terms": concept_graph_neighbor_terms,
                "concept_graph_terms_added": concept_graph_additions,
                "law_name": state.get("law_name"),
                "article_number": state.get("article_number"),
                "perspective": state.get("perspective"),
            },
            output={
                "articles": [chunk.summary() for chunk in chunks],
                "seed_count": len(seeds),
                "expanded_count": len(chunks),
            },
        )
        return {"chunks": chunks}

    @observe(
        name="document-grader",
        as_type="evaluator",
        capture_input=False,
        capture_output=False,
    )
    def _grade_documents(self, state: RAGState) -> dict[str, Any]:
        chunks = state.get("chunks") or []
        language = state.get("language", "en")
        if not chunks:
            grade = GradeResult(
                relevant=False,
                evidence_status="no_match",
                reason="No chunks retrieved.",
            )
        else:
            try:
                grade = self._llm.complete_json(
                    system=grader_system(),
                    user=grader_user(
                        state["question"],
                        language,
                        format_excerpts(chunks),
                    ),
                    response_model=GradeResult,
                    max_tokens=600,
                )
            except Exception as exc:
                if self._raise_llm_errors and isinstance(
                    exc, (GroqTimeoutError, GroqRateLimitError)
                ):
                    raise
                logger.warning(
                    "Document grader failed; failing closed.",
                    exc_info=True,
                )
                grade = GradeResult(
                    relevant=False,
                    evidence_status="no_match",
                    reason="Grader error; failing closed.",
                )

        relevant = bool(grade.relevant)
        status = grade.evidence_status
        if relevant and status not in {"sufficient", "incomplete"}:
            relevant = False
        if not relevant and status == "sufficient":
            status = "no_match"

        update_span(
            input={"article_numbers": [chunk.article_number for chunk in chunks]},
            output={
                "relevant": relevant,
                "evidence_status": status,
                "reason": grade.reason,
            },
        )
        return {
            "relevant": relevant,
            "evidence_status": status,
            "grade_reason": grade.reason,
        }

    @observe(
        name="citation-generator",
        as_type="chain",
        capture_input=False,
        capture_output=False,
    )
    def _generate_answer(self, state: RAGState) -> dict[str, Any]:
        language = state.get("language") or detect_language(state["question"])
        chunks = state.get("chunks") or []
        grader_status = state.get("evidence_status") or (
            "sufficient" if state.get("relevant") else "no_match"
        )
        if grader_status not in EvidenceStatuses:
            grader_status = "no_match"

        if not state.get("relevant"):
            return self._fallback_response(
                state,
                language,
                state.get("grade_reason", "No relevant articles."),
                grader_status,
            )

        try:
            generated = self._llm.complete_json(
                system=answer_system(language),
                user=answer_user(
                    state["question"],
                    language,
                    format_excerpts(chunks),
                ),
                response_model=GeneratedAnswer,
                max_tokens=1400,
            )
        except Exception as exc:
            if self._raise_llm_errors and isinstance(
                exc, (GroqTimeoutError, GroqRateLimitError)
            ):
                raise
            logger.warning(
                "Generator returned an invalid or empty response; "
                "returning fallback.",
                exc_info=True,
            )
            return self._fallback_response(
                state,
                language,
                "Generator returned an invalid or empty response.",
                "incomplete",
            )

        if not generated.answer.strip():
            logger.warning("Generator returned a blank answer; returning fallback.")
            return self._fallback_response(
                state,
                language,
                "Generator returned a blank answer.",
                "incomplete",
            )

        if generated.evidence_status == "insufficient":
            status = "incomplete" if grader_status == "sufficient" else grader_status
            return self._fallback_response(
                state,
                language,
                "Generator stated that the excerpts do not support an answer.",
                status,
            )

        groups, unresolved = self._resolve_citations(
            generated.used_articles, chunks
        )
        if not groups:
            logger.warning("Generator cited no retrieved article; returning fallback.")
            return self._fallback_response(
                state,
                language,
                "Generator cited no retrieved article.",
                "incomplete",
            )
        if unresolved:
            logger.warning(
                "Generator cited identifiers absent from the supplied context: %s",
                unresolved,
            )
            return self._fallback_response(
                state,
                language,
                "Generator cited identifiers absent from the supplied context.",
                "incomplete",
            )

        cited_text = "\n\n".join(
            chunk.text for group in groups for chunk in group
        )
        normalized_context = _normalize_evidence(cited_text)
        quotes = [
            str(quote).strip()
            for quote in generated.supporting_quotes
            if str(quote).strip()
        ]
        if not quotes:
            logger.warning("Generator supplied no supporting quotes; failing closed.")
            return self._fallback_response(
                state,
                language,
                "Generator supplied no supporting quotes.",
                "incomplete",
            )
        for quote in quotes:
            normalized_quote = _normalize_evidence(quote)
            if len(normalized_quote) < 6 or normalized_quote not in normalized_context:
                logger.warning(
                    "Generator quote is not verbatim from the cited context: %r",
                    quote[:120],
                )
                return self._fallback_response(
                    state,
                    language,
                    "Generator quote is not grounded in the cited context.",
                    "incomplete",
                )

        context_articles = _context_article_values(chunks)
        invented = [
            value
            for value in _answer_article_values(generated.answer)
            if value not in context_articles
        ]
        if invented:
            logger.warning(
                "Generator referenced article numbers absent from context: %s",
                invented,
            )
            return self._fallback_response(
                state,
                language,
                "Generator referenced article numbers absent from context.",
                "incomplete",
            )

        effective_status: AnswerEvidenceStatus = generated.evidence_status
        if grader_status == "incomplete":
            effective_status = "incomplete"

        citations: list[dict[str, Any]] = []
        excerpt_sections: list[str] = []
        for group in groups:
            first = group[0]
            group_pages = sorted(
                {page for chunk in group for page in chunk.pages}
            )
            source_starts = [
                chunk.source_start
                for chunk in group
                if chunk.source_start is not None
            ]
            source_ends = [
                chunk.source_end
                for chunk in group
                if chunk.source_end is not None
            ]
            citations.append(
                {
                    "article_number": first.article_number or None,
                    "citation_label": first.citation_label,
                    "law_name_ar": first.law_name_ar,
                    "law_name_fr": first.law_name_fr,
                    "source_file": first.source_file,
                    "document_id": first.document_id,
                    "parent_node_id": first.parent_node_id,
                    "provision_scope": first.provision_scope,
                    "parent_hierarchy": list(first.parent_hierarchy),
                    "page_start": group_pages[0] if group_pages else None,
                    "page_end": group_pages[-1] if group_pages else None,
                    "source_start": min(source_starts) if source_starts else None,
                    "source_end": max(source_ends) if source_ends else None,
                    "chunk_ids": [
                        chunk.chunk_id for chunk in group if chunk.chunk_id
                    ],
                    "chunk_parts": [chunk.chunk_part for chunk in group],
                    "amending_law": first.amending_law,
                    "amending_article": first.amending_article,
                    "target_law": first.target_law,
                    "target_article": first.target_article,
                }
            )
            excerpt_sections.append("\n\n".join(chunk.text for chunk in group))

        answer = generated.answer.strip()
        if effective_status == "incomplete":
            note = INSUFFICIENCY_NOTES.get(
                language, INSUFFICIENCY_NOTES["en"]
            )
            if note not in answer:
                answer = f"{answer}\n\n{note}"

        if not any(
            self._citation_mentioned(citation, answer) for citation in citations
        ):
            footer_label = CITATION_FOOTER.get(language, CITATION_FOOTER["en"])
            footer = "; ".join(
                f"{citation['citation_label']} — {citation['law_name_ar']}"
                for citation in citations
            )
            answer = f"{answer}\n\n{footer_label}: {footer}"

        if (
            self._article_180_cited(groups)
            or "180" in _answer_article_values(answer)
        ) and self._article_180_needs_clarification(answer):
            clarification = ARTICLE_180_CLARIFICATIONS.get(
                language, ARTICLE_180_CLARIFICATIONS["en"]
            )
            if clarification not in answer:
                answer = f"{answer}\n\n{clarification}"

        disclaimer = translation_disclaimer(language)
        if disclaimer and disclaimer not in answer:
            answer = f"{answer}\n\n{disclaimer}"

        confidence_score = self._evidence_confidence(
            groups,
            grounded_quotes=len(quotes),
            effective_status=effective_status,
        )
        latency_ms = self._latency_ms(state)
        update_span(
            output={
                "citations": citations,
                "evidence_status": effective_status,
                "confidence_score": confidence_score,
                "answer_chars": len(answer),
            },
            metadata={"latency_ms": latency_ms},
        )
        return {
            "answer": answer,
            "official_arabic_excerpt": "\n\n---\n\n".join(excerpt_sections),
            "citations": citations,
            "confidence_score": confidence_score,
            "latency_ms": latency_ms,
            "evidence_status": effective_status,
        }

    @staticmethod
    def _article_180_cited(
        groups: Sequence[Sequence[RetrievedChunk]],
    ) -> bool:
        return any(
            normalize_article_key(chunk.article_number) == "180"
            for group in groups
            for chunk in group
        )

    @staticmethod
    def _article_180_needs_clarification(answer: str) -> bool:
        normalized = normalize_arabic(answer).casefold()
        for match in _ARTICLE_180_BLANKET_CLAIM.finditer(normalized):
            prefix = normalized[max(0, match.start() - 80) : match.start()]
            if not _NEGATION_TAIL.search(prefix):
                return True
        return False

    @staticmethod
    def _evidence_confidence(
        groups: Sequence[Sequence[RetrievedChunk]],
        *,
        grounded_quotes: int,
        effective_status: AnswerEvidenceStatus,
    ) -> float:
        """Compute a deterministic evidence signal, never an LLM self-score."""
        if not groups:
            return 0.0

        retrieval_scores: list[float] = []
        coverage_scores: list[float] = []
        for group in groups:
            scores: list[float] = []
            for chunk in group:
                if chunk.rerank_score is not None:
                    scores.append(
                        1.0 / (1.0 + math.exp(-float(chunk.rerank_score)))
                    )
                else:
                    scores.append(min(1.0, max(0.0, chunk.retrieval_score)))
            retrieval_scores.append(max(scores) if scores else 0.0)

            parts = {chunk.chunk_part for chunk in group}
            total = max(
                (chunk.chunk_total for chunk in group), default=1
            )
            coverage_scores.append(
                min(1.0, len(parts) / max(1, total))
            )

        retrieval_signal = sum(retrieval_scores) / len(retrieval_scores)
        coverage_signal = sum(coverage_scores) / len(coverage_scores)
        quote_signal = min(1.0, grounded_quotes / 2.0)
        citation_signal = min(1.0, len(groups) / 2.0)

        score = (
            0.40 * retrieval_signal
            + 0.30 * coverage_signal
            + 0.20 * quote_signal
            + 0.10 * citation_signal
        )
        if effective_status == "incomplete":
            score = min(score, 0.60)
        return round(min(0.95, max(0.05, score)), 3)

    @staticmethod
    def _citation_mentioned(citation: dict[str, Any], answer: str) -> bool:
        normalized_answer = normalize_arabic(answer).casefold()
        for key in ("citation_label", "article_number"):
            value = citation.get(key)
            if value and normalize_arabic(str(value)).casefold() in normalized_answer:
                return True
        return False

    @staticmethod
    def _citation_label_key(label: str) -> str:
        return normalize_arabic(label).casefold()

    @classmethod
    def _citation_index(
        cls,
        chunks: Sequence[RetrievedChunk],
    ) -> tuple[
        dict[tuple[str, ...], list[RetrievedChunk]],
        dict[str, list[RetrievedChunk]],
        dict[str, list[tuple[str, ...]]],
        dict[str, list[tuple[str, ...] | str]],
        dict[str, tuple[str, ...] | str],
        dict[str, list[tuple[str, ...]]],
    ]:
        article_groups: dict[tuple[str, ...], list[RetrievedChunk]] = {}
        null_groups: dict[str, list[RetrievedChunk]] = {}
        article_index: dict[str, list[tuple[str, ...]]] = {}
        label_index: dict[str, list[tuple[str, ...] | str]] = {}
        chunk_index: dict[str, tuple[str, ...] | str] = {}
        node_index: dict[str, list[tuple[str, ...]]] = {}

        for chunk in chunks:
            article_value = normalize_article_key(chunk.article_number)
            if article_value:
                group_key = (
                    chunk.document_id or chunk.source_file,
                    chunk.parent_node_id,
                    article_value,
                    chunk.provision_scope,
                    chunk.amending_law or "",
                    chunk.amending_article or "",
                    chunk.target_law or "",
                    chunk.target_article or "",
                )
                article_groups.setdefault(group_key, []).append(chunk)
                article_index.setdefault(article_value, []).append(group_key)
                if chunk.chunk_id:
                    chunk_index[chunk.chunk_id] = group_key
                if chunk.parent_node_id:
                    node_index.setdefault(chunk.parent_node_id, []).append(
                        group_key
                    )
                continue

            # Null-article provisions have no legal article identity. Keep each
            # chunk separate and cite it by document and page.
            group_key = chunk.chunk_id or (
                f"{chunk.source_file}:{chunk.pages}:{chunk.chunk_part}:{chunk.text}"
            )
            if group_key in null_groups:
                continue
            null_groups[group_key] = [chunk]
            labels = {chunk.citation_label, chunk.source_file}
            labels.update(
                f"{chunk.source_file}، صفحة {page}" for page in chunk.pages
            )
            if chunk.document_id:
                labels.add(chunk.document_id)
            if chunk.parent_node_id:
                labels.add(chunk.parent_node_id)
            if chunk.chunk_id:
                labels.add(chunk.chunk_id)
            for label in labels:
                label_index.setdefault(
                    cls._citation_label_key(label), []
                ).append(group_key)
            if chunk.chunk_id:
                chunk_index[chunk.chunk_id] = group_key

        return (
            article_groups,
            null_groups,
            article_index,
            label_index,
            chunk_index,
            node_index,
        )

    @classmethod
    def _resolve_citations(
        cls,
        used_articles: Sequence[str],
        chunks: Sequence[RetrievedChunk],
    ) -> tuple[list[list[RetrievedChunk]], list[str]]:
        (
            article_groups,
            null_groups,
            article_index,
            label_index,
            chunk_index,
            node_index,
        ) = cls._citation_index(chunks)

        group_keys: list[tuple[str, ...] | str] = []
        unresolved: list[str] = []
        seen: set[tuple[str, ...] | str] = set()

        for raw_value in used_articles:
            raw_text = str(raw_value).strip()
            if not raw_text:
                unresolved.append(str(raw_value))
                continue

            candidates: list[tuple[str, ...] | str] = []
            if raw_text in chunk_index:
                candidates = [chunk_index[raw_text]]
            elif raw_text in node_index:
                candidates = list(node_index[raw_text])
            else:
                article_value = normalize_article_key(raw_text)
                if article_value and article_value in article_index:
                    candidates = list(article_index[article_value])
                else:
                    label_key = cls._citation_label_key(raw_text)
                    candidates = list(label_index.get(label_key, []))

            if not candidates:
                unresolved.append(raw_text)
                continue
            for group_key in candidates:
                if group_key not in seen:
                    seen.add(group_key)
                    group_keys.append(group_key)

        groups: list[list[RetrievedChunk]] = []
        for group_key in group_keys:
            if isinstance(group_key, tuple):
                groups.append(
                    sorted(article_groups[group_key], key=_chunk_order)
                )
            else:
                groups.append(null_groups[group_key])
        return groups, unresolved

    @classmethod
    def _cited_groups(
        cls,
        used_articles: Sequence[str],
        chunks: Sequence[RetrievedChunk],
    ) -> list[list[RetrievedChunk]]:
        groups, _ = cls._resolve_citations(used_articles, chunks)
        return groups

    def _fallback_response(
        self,
        state: RAGState,
        language: str,
        reason: str,
        status: str = "no_match",
    ) -> dict[str, Any]:
        if status not in EvidenceStatuses:
            status = "no_match"
        latency_ms = self._latency_ms(state)
        update_span(
            output={"fallback": True, "reason": reason, "status": status},
            metadata={"latency_ms": latency_ms},
        )
        return {
            "answer": fallback_answer(language, status),
            "official_arabic_excerpt": "",
            "citations": [],
            "confidence_score": 0.0,
            "latency_ms": latency_ms,
            "language": language,
            "evidence_status": status,
        }

    @staticmethod
    def _latency_ms(state: RAGState) -> int:
        started_at = state.get("started_at")
        if not started_at:
            return 0
        return int((time.perf_counter() - started_at) * 1000)


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdout()
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        prog="python -m src.rag.graph",
        description="Ask a cross-lingual question against the official Arabic index.",
    )
    parser.add_argument("question", nargs="+", help="Question in Arabic, French, or English.")
    args = parser.parse_args(argv)
    question = " ".join(args.question)

    try:
        response = MoroccanLawRAG().answer(question)
    finally:
        flush_tracing()

    sys.stdout.write(json.dumps(response, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
