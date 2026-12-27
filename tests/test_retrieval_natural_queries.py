"""Validation for the curated natural-language retrieval dataset."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from src.arabic_text import normalize_arabic, normalize_article_key

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET = PROJECT_ROOT / "evaluation" / "retrieval_natural_queries.jsonl"
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"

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


def _corpus_articles() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for path in CHUNKS_DIR.glob("*.jsonl"):
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                found.add(
                    (
                        _normalize_document(row.get("source_file")),
                        normalize_article_key(row.get("article_number")) or "",
                    )
                )
    return found


def test_natural_dataset_has_about_thirty_well_formed_queries() -> None:
    rows = _rows()
    assert 28 <= len(rows) <= 35
    ids = [row["query_id"] for row in rows]
    assert len(ids) == len(set(ids))

    for row in rows:
        assert row["language"] in LANGUAGES
        assert row["perspective"] in PERSPECTIVES
        assert row["law"] in LAWS
        assert row["query_type"]
        assert len(row["query"].strip()) >= 20
        assert normalize_arabic(row["query_ar"]).strip()
        assert normalize_arabic(row["alternative_query_ar"]).strip()
        assert normalize_arabic(row["perspective_query_ar"]).strip()
        assert len({
            row["query_ar"],
            row["alternative_query_ar"],
            row["perspective_query_ar"],
        }) == 3
        assert row["expected_sources"]
        for expected in row["expected_sources"]:
            assert expected["document_id"]
            assert normalize_article_key(expected["article_number"])
            assert expected.get("provision_scope", "main") == "main"


def test_natural_queries_do_not_name_articles_or_laws() -> None:
    article_patterns = (
        re.compile(r"(?:المادة|الفصل)\s*[0-9٠-٩]+"),
        re.compile(r"\b(?:article|art\.?)\s*(?:n[°o]?\s*)?[0-9]+", re.IGNORECASE),
    )
    for row in _rows():
        query = row["query"]
        for pattern in article_patterns:
            assert not pattern.search(query), (row["query_id"], query)
        folded = query.casefold()
        for marker in LAW_MARKERS:
            assert marker.casefold() not in folded, (row["query_id"], marker)


def test_expected_articles_exist_in_the_indexed_corpus() -> None:
    corpus = _corpus_articles()
    missing: list[tuple[str, str, str]] = []
    for row in _rows():
        for expected in row["expected_sources"]:
            key = (
                _normalize_document(expected["document_id"]),
                normalize_article_key(expected["article_number"]) or "",
            )
            if key not in corpus:
                missing.append((row["query_id"], key[0], key[1]))
    assert not missing, missing


@pytest.mark.parametrize("law", sorted(LAWS))
def test_every_law_has_multiple_natural_queries(law: str) -> None:
    assert sum(row["law"] == law for row in _rows()) >= 6
