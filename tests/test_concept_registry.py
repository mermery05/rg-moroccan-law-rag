"""Validation for Stage 1 concepts, dataset, registry, and evaluation gate."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.arabic_text import (
    contains_arabic,
    normalize_arabic,
    normalize_article_key,
)
from src.config import Settings
from src.rag.concepts import (
    ALLOWED_STATUSES,
    expand_query_with_concepts,
    load_concept_registry,
    match_concepts,
)
from src.rag.prompts import query_analyzer_system
from tools.evaluate_concept_registry import gate_entry_decision

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = PROJECT_ROOT / "evaluation" / "retrieval_vocabulary_queries.jsonl"
REGISTRY_PATH = PROJECT_ROOT / "src" / "rag" / "concept_registry.v1.json"
REPORT_PATH = PROJECT_ROOT / "evaluation" / "concept_registry_evaluation.json"
QALAM_CHUNKS_DIR = PROJECT_ROOT / "data" / "qalam_final_chunks"

LANGUAGES = {"ar", "darija", "arabizi", "fr", "en"}
PERSPECTIVES = {
    "employee",
    "employer",
    "consumer",
    "business_owner",
    "tenant",
    "landlord",
    "borrower",
    "bank_customer",
    "data_subject",
    "citizen",
    "administrative_user",
    "other",
}
LAWS = {
    "code_travail",
    "code_commerce",
    "banking_law",
    "data_protection_law",
    "administrative_procedures_law",
}
EXPECTED_DOCUMENTS = {
    "code_travail": "code_travail",
    "code_commerce": "1-القانون-رقم-15.95-المتعلق-بمدونة-التجارة",
    "banking_law": "loi bancaire ar 22 v2 web",
    "data_protection_law": "loi 09 08 ar",
    "administrative_procedures_law": (
        "قانون_تبسيط_المساطر_والاجراءات_الادارية_ المغرب _رقم_55 19"
    ),
}
LAW_MARKERS = (
    "مدونة الشغل",
    "مدونة التجارة",
    "القانون رقم",
    "loi n",
    "loi sur",
    "code du travail",
    "code de commerce",
    "loi bancaire",
    "15.95",
    "103.12",
    "09-08",
    "09.08",
    "55.19",
)
_PUNCTUATION = re.compile(r"[^\w\u0600-\u06ff]+", re.UNICODE)
_SPACES = re.compile(r"\s+")


def _normalize_document(value: Any) -> str:
    if value is None:
        return ""
    text = normalize_arabic(str(value)).casefold().strip().replace("\\", "/")
    name = text.rsplit("/", 1)[-1]
    if name.endswith(".pdf"):
        name = name[:-4]
    return _SPACES.sub(" ", _PUNCTUATION.sub(" ", name)).strip()


def _rows() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def _fold_latin(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )


def _alias_key(text: str) -> str:
    return (
        normalize_arabic(text)
        if contains_arabic(text)
        else _SPACES.sub(" ", _fold_latin(text)).strip()
    )


def _qalam_chunks() -> dict[str, dict[str, Any]]:
    chunks: dict[str, dict[str, Any]] = {}
    for path in QALAM_CHUNKS_DIR.glob("*.chunks.json"):
        for chunk in json.loads(path.read_text(encoding="utf-8")):
            chunks[chunk["chunk_id"]] = chunk
    return chunks


def _qalam_articles() -> set[tuple[str, str]]:
    return {
        (
            _normalize_document(chunk.get("source_file")),
            normalize_article_key(chunk.get("article_number")) or "",
        )
        for chunk in _qalam_chunks().values()
    }


def test_vocabulary_dataset_shape_distribution_and_corpus_targets() -> None:
    rows = _rows()
    registry = load_concept_registry()
    assert len(rows) == 30
    assert [row["query_id"] for row in rows] == [
        f"V{index:03d}" for index in range(1, 31)
    ]

    per_law = Counter(row["law"] for row in rows)
    assert per_law == {law: 6 for law in LAWS}
    for law in LAWS:
        language_counts = Counter(
            row["language"] for row in rows if row["law"] == law
        )
        assert language_counts == {
            "darija": 2,
            "arabizi": 1,
            "fr": 1,
            "en": 1,
            "ar": 1,
        }

    corpus_articles = _qalam_articles()
    target_ids = [row["target_concept_id"] for row in rows]
    assert sorted(target_ids) == sorted(
        entry.concept_id for entry in registry.entries
    )
    assert len(target_ids) == len(set(target_ids))

    for row in rows:
        assert row["language"] in LANGUAGES
        assert row["perspective"] in PERSPECTIVES
        assert row["query_type"]
        assert len(row["query"].strip()) >= 15
        assert normalize_arabic(row["query_ar"]).strip()
        assert row.get("notes", "").strip()
        assert len(row["expected_sources"]) == 1
        expected = row["expected_sources"][0]
        assert expected["document_id"] == EXPECTED_DOCUMENTS[row["law"]]
        assert expected.get("provision_scope", "main") == "main"
        article = normalize_article_key(expected["article_number"])
        assert article
        assert (
            _normalize_document(expected["document_id"]),
            article,
        ) in corpus_articles, (row["query_id"], expected)


def test_vocabulary_queries_do_not_leak_article_or_law_names() -> None:
    article_patterns = (
        re.compile(r"(?:المادة|الفصل)\s*[0-9٠-٩]+"),
        re.compile(
            r"\b(?:article|art\.?)\s*(?:n[°o]?\s*)?[0-9]+",
            re.IGNORECASE,
        ),
    )
    for row in _rows():
        for field in ("query", "query_ar"):
            text = row[field]
            for pattern in article_patterns:
                assert not pattern.search(text), (row["query_id"], field)
            folded = text.casefold()
            for marker in LAW_MARKERS:
                assert marker.casefold() not in folded, (
                    row["query_id"],
                    field,
                    marker,
                )


def test_every_vocabulary_row_triggers_only_its_target_via_aliases() -> None:
    registry = load_concept_registry()
    by_id = registry.entries_by_id()
    for row in _rows():
        target = row["target_concept_id"]
        for field in ("query", "query_ar"):
            matches = match_concepts(
                row[field],
                registry,
                laws=[row["law"]],
                statuses=None,
            )
            assert [match.concept_id for match in matches] == [target], (
                row["query_id"],
                field,
            )
        canonical = normalize_arabic(by_id[target].canonical_ar)
        assert canonical not in normalize_arabic(row["query_ar"]), row[
            "query_id"
        ]


def test_registry_schema_alias_uniqueness_and_decisions() -> None:
    payload = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    registry = load_concept_registry()
    assert payload["schema_version"] == 1
    assert payload["registry_version"] == "concept_registry.v1"
    assert payload["created"]
    assert len(registry.entries) == 30

    alias_owners: dict[str, str] = {}
    for entry in registry.entries:
        assert entry.law in LAWS
        assert entry.canonical_ar.strip()
        assert entry.status in ALLOWED_STATUSES
        assert entry.aliases
        assert entry.source_articles
        assert entry.evidence
        canonical_key = normalize_arabic(entry.canonical_ar)
        for alias in entry.aliases:
            key = _alias_key(alias.text)
            assert key
            assert key != canonical_key, (entry.concept_id, alias.text)
            assert key not in alias_owners, (
                key,
                alias_owners.get(key),
                entry.concept_id,
            )
            alias_owners[key] = entry.concept_id
        decision = entry.decision
        for key in (
            "reason",
            "evaluated_on",
            "triggered_query_ids",
            "baseline",
            "expanded",
            "deltas",
        ):
            assert key in decision, (entry.concept_id, key)
        assert str(decision["reason"]).strip()
        assert decision["evaluated_on"]
        assert decision["triggered_query_ids"]
        assert decision["baseline"] is not None
        assert decision["expanded"] is not None
        assert decision["deltas"] is not None

        deltas = decision["deltas"]
        if entry.status == "approved":
            assert deltas["hit_at_5"] >= 0
            assert deltas["hit_at_5"] > 0 or deltas["mrr"] > 0
        elif entry.status == "rejected":
            assert deltas["hit_at_5"] < 0
        else:
            assert deltas["hit_at_5"] == 0
            assert deltas["mrr"] <= 0


def test_registry_evidence_is_corpus_grounded() -> None:
    chunks = _qalam_chunks()
    registry = load_concept_registry()
    for entry in registry.entries:
        expected_document = _normalize_document(
            EXPECTED_DOCUMENTS[entry.law]
        )
        canonical_norm = normalize_arabic(entry.canonical_ar)
        for evidence in entry.evidence:
            assert evidence.article_number in entry.source_articles
            chunk = chunks.get(evidence.chunk_id)
            assert chunk is not None, (entry.concept_id, evidence.chunk_id)
            assert _normalize_document(chunk.get("source_file")) == (
                expected_document
            ), (entry.concept_id, chunk.get("source_file"))
            assert normalize_article_key(
                chunk.get("article_number")
            ) == normalize_article_key(evidence.article_number), (
                entry.concept_id,
                evidence.article_number,
            )
            chunk_text = normalize_arabic(chunk["text"])
            assert canonical_norm in chunk_text, (
                entry.concept_id,
                entry.canonical_ar,
            )
            assert normalize_arabic(evidence.matched_phrase) in chunk_text


def test_concept_matching_is_approved_only_and_preserves_query() -> None:
    registry = load_concept_registry()
    approved_syndic = replace(
        registry.entry("commerce_syndic"), status="approved"
    )
    candidate_pledge = replace(
        registry.entry("commerce_business_pledge"), status="candidate"
    )
    test_registry = replace(
        registry, entries=(approved_syndic, candidate_pledge)
    )

    matches = match_concepts(
        "Qui est le syndic dans cette procédure ?", test_registry
    )
    assert [match.concept_id for match in matches] == ["commerce_syndic"]
    assert all(
        match.entry.status == "approved" for match in matches
    )

    candidate_query = "pledge of business assets"
    assert match_concepts(candidate_query, test_registry) == []
    assert [
        match.concept_id
        for match in match_concepts(
            candidate_query, test_registry, statuses=None
        )
    ] == ["commerce_business_pledge"]
    unchanged, added = expand_query_with_concepts(
        candidate_query, test_registry
    )
    assert unchanged == candidate_query
    assert added == []

    query = "Qui est le syndic dans cette procédure ?"
    expanded, added = expand_query_with_concepts(query, test_registry)
    assert expanded == f"{query} السنديك"
    assert added == ["السنديك"]
    again, added_again = expand_query_with_concepts(expanded, test_registry)
    assert again == expanded
    assert added_again == []


def test_concept_matching_handles_arabic_normalization_and_latin_boundaries() -> None:
    registry = load_concept_registry()
    approved_disqualification = replace(
        registry.entry("commerce_disqualification"), status="approved"
    )
    approved_fixed_term = replace(
        registry.entry("labour_fixed_term_contract"), status="approved"
    )
    approved_trial = replace(
        registry.entry("labour_trial_period"), status="approved"
    )
    test_registry = replace(
        registry,
        entries=(
            approved_disqualification,
            approved_fixed_term,
            approved_trial,
        ),
    )

    arabic_matches = match_concepts(
        "ما هي حالة سقوط الاهلية التجارية؟", test_registry
    )
    assert [match.concept_id for match in arabic_matches] == [
        "commerce_disqualification"
    ]

    french_matches = match_concepts(
        "Le contrat a duree determinee est signe pendant la periode d'essai.",
        test_registry,
    )
    assert {match.concept_id for match in french_matches} == {
        "labour_fixed_term_contract",
        "labour_trial_period",
    }
    assert match_concepts("syndics", test_registry) == []
    assert match_concepts("période d’essai", test_registry)
    assert match_concepts("période d'essai", test_registry)


def test_prompt_hints_only_append_when_supplied() -> None:
    base = query_analyzer_system(include_reformulation=False)
    assert "Approved corpus concept hints" not in base
    assert (
        query_analyzer_system(
            include_reformulation=False, concept_hints=()
        )
        == base
    )
    assert (
        query_analyzer_system(
            include_reformulation=False, concept_hints=("  ", "")
        )
        == base
    )

    with_hints = query_analyzer_system(
        include_reformulation=False,
        concept_hints=("السنديك", " مسطرة المصالحة ", ""),
    )
    assert "Approved corpus concept hints" in with_hints
    assert "- السنديك" in with_hints
    assert "- مسطرة المصالحة" in with_hints
    assert '"translated_query_ar"' in with_hints
    assert '"alternative_query_ar"' not in with_hints


def test_concept_registry_runtime_switch_is_default_off() -> None:
    assert (
        Settings.model_fields["rag_enable_concept_registry"].default is False
    )
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "RAG_ENABLE_CONCEPT_REGISTRY=false" in env_example


def _bundle(
    queries: int,
    *,
    hit_at_5: int,
    mrr: float,
    hit_at_1: int = 0,
) -> dict[str, Any]:
    return {
        "queries": queries,
        "hit_at_1": hit_at_1,
        "hit_at_1_rate": hit_at_1 / queries,
        "hit_at_3": hit_at_5,
        "hit_at_5": hit_at_5,
        "hit_at_5_rate": hit_at_5 / queries,
        "mrr": mrr,
        "ndcg_at_5": mrr,
        "context_precision_at_5": mrr,
        "provision_coverage_at_5": mrr,
    }


def test_gate_approves_improvement_and_rejects_hit5_regression() -> None:
    status, decision = gate_entry_decision(
        triggered_query_ids=["V001"],
        baseline=_bundle(1, hit_at_5=0, mrr=0.0),
        expanded=_bundle(1, hit_at_5=1, mrr=1.0),
        evaluated_on="2026-12-27",
    )
    assert status == "approved"
    assert decision["evaluated_on"] == "2026-12-27"
    assert decision["deltas"]["hit_at_5"] == 1
    assert decision["baseline"]["hit_at_5"] == 0
    assert decision["expanded"]["hit_at_5"] == 1
    assert "Approved" in decision["reason"]

    status, decision = gate_entry_decision(
        triggered_query_ids=["V002"],
        baseline=_bundle(1, hit_at_5=1, mrr=1.0),
        expanded=_bundle(1, hit_at_5=0, mrr=0.0),
        evaluated_on="2026-12-27",
    )
    assert status == "rejected"
    assert decision["deltas"]["hit_at_5"] == -1
    assert "Rejected" in decision["reason"]


def test_gate_keeps_neutral_and_untriggered_entries_as_candidates() -> None:
    status, decision = gate_entry_decision(
        triggered_query_ids=["V003"],
        baseline=_bundle(1, hit_at_5=1, mrr=1.0),
        expanded=_bundle(1, hit_at_5=1, mrr=1.0),
        evaluated_on="2026-12-27",
    )
    assert status == "candidate"
    assert decision["deltas"]["hit_at_5"] == 0
    assert decision["deltas"]["mrr"] == 0.0
    assert "Neutral" in decision["reason"]

    status, decision = gate_entry_decision(
        triggered_query_ids=[],
        baseline=None,
        expanded=None,
        evaluated_on="2026-12-27",
    )
    assert status == "candidate"
    assert decision["triggered_query_ids"] == []
    assert decision["baseline"] is None
    assert decision["expanded"] is None
    assert decision["deltas"] is None
    assert "No vocabulary query triggers" in decision["reason"]


def test_committed_evaluation_report_matches_registry_and_guard() -> None:
    assert REPORT_PATH.exists()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    registry = load_concept_registry()

    assert report["guard"]["passed"] is True
    assert report["guard"]["vocabulary_hit_at_5_regressions"] == []
    assert report["guard"]["natural_hit_at_5_regressions"] == []
    summary = report["summary"]
    assert summary["entries"] == 30
    assert (
        summary["approved"] + summary["candidate"] + summary["rejected"]
        == 30
    )
    assert summary["approved"] >= 1

    for entry in registry.entries:
        result = report["entry_results"][entry.concept_id]
        assert report["proposed_statuses"][entry.concept_id] == (
            result["proposed_status"]
        )
        assert entry.status == result["proposed_status"]
        assert entry.decision == result["decision"]

    for dataset_name in ("vocabulary", "natural"):
        combined = report["combined"][dataset_name]
        assert (
            combined["expanded"]["hit_at_5"]
            >= combined["baseline"]["hit_at_5"]
        )
        assert combined["expanded"]["mrr"] >= combined["baseline"]["mrr"]
        assert combined["hit_at_5_regressions"] == []
