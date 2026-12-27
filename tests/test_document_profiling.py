"""Unit tests for sample-based LLM document profiling (mocked LLM, no API calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ingestion.document_profiler import (
    PROFILE_VERSION,
    DocumentProfile,
    DocumentProfilePayload,
    ProfilingError,
    SampleBudget,
    profile_document,
    select_representative_samples,
)


class _StubLLM:
    def __init__(self, payload: DocumentProfilePayload | Exception) -> None:
        self._payload = payload
        self.calls = 0

    def complete_json(self, *, system: str, user: str, response_model, max_tokens: int):
        self.calls += 1
        if isinstance(self._payload, Exception):
            raise self._payload
        return response_model.model_validate(self._payload.model_dump())


def _sample_multipage_doc() -> str:
    pages = []
    for i in range(1, 13):
        if i == 1:
            body = "ظهير شريف رقم 1.09.15 صادر في 18 فبراير 2009\nمقدمة وتمهيد"
        elif i == 4:
            body = "# الباب الأول: أحكام عامة\n## المادة 1\nنص المادة الأولى."
        elif i == 7:
            body = "5 المادة\nنص المادة الخامسة بصيغة الرقم أولا\n\ufffd نص مشوه"
        elif i == 12:
            body = "## الباب الثامن: أحكام انتقالية\n### المادة 67\nيسري مفعول هذا القانون."
        else:
            body = f"محتوى عادي في الصفحة {i} يتضمن فقرات قانونية متعددة."
        pages.append(f"[[PDF_PAGE:{i}]]\n\n{body}")
    return "\n\n".join(pages)


def test_representative_sample_selection_covers_regions_and_respects_budget() -> None:
    content = _sample_multipage_doc()
    budget = SampleBudget(max_chars=1800, max_pages=6, max_chars_per_page=400)
    samples = select_representative_samples(content, budget=budget)

    pages = [s.page for s in samples]
    reasons = {s.page: s.reason for s in samples}

    assert 1 in pages  # beginning
    assert 12 in pages  # end
    assert 7 in pages  # middle / number-first / OCR suspect
    assert "beginning" in reasons[1]
    assert "end" in reasons[12]
    assert len(samples) <= 6
    assert sum(s.char_count for s in samples) <= 1800


def test_valid_llm_profile_response_and_caching(tmp_path: Path) -> None:
    content = _sample_multipage_doc()
    payload = DocumentProfilePayload(
        document_type="law",
        language="ar",
        hierarchy_levels=[
            {
                "level_name": "الباب",
                "rank": 1,
                "parent_level": None,
                "observed_patterns": ["الباب الأول"],
                "examples": [{"page": 12, "example": "الباب الثامن: أحكام انتقالية"}],
                "status": "observed",
            }
        ],
        article_heading_patterns=[
            {
                "pattern_name": "label_first",
                "description": "المادة متبوعة بالرقم",
                "format_style": "label_first",
                "examples": [{"page": 12, "example": "المادة 67"}],
                "status": "observed",
            },
            {
                "pattern_name": "number_first",
                "description": "الرقم متبوع بكلمة المادة",
                "format_style": "number_first",
                "examples": [{"page": 7, "example": "5 المادة"}],
                "status": "observed",
            },
        ],
        special_cases_and_uncertainties=["OCR noise observed on page 7"],
    )
    llm = _StubLLM(payload)

    first = profile_document(
        content,
        source_file="test_law.pdf",
        llm=llm,
        cache_dir=tmp_path,
    )
    assert isinstance(first, DocumentProfile)
    assert first.profile_version == PROFILE_VERSION
    assert llm.calls == 1

    # Second call uses cache without invoking LLM
    second = profile_document(
        content,
        source_file="test_law.pdf",
        llm=llm,
        cache_dir=tmp_path,
    )
    assert llm.calls == 1
    assert second.content_hash == first.content_hash

    # Stale profile version in cache triggers re-profiling
    cache_files = list(tmp_path.glob("*.profile.json"))
    assert len(cache_files) == 1
    raw = json.loads(cache_files[0].read_text(encoding="utf-8"))
    raw["profile_version"] = "0.0.1"
    cache_files[0].write_text(json.dumps(raw), encoding="utf-8")

    third = profile_document(
        content,
        source_file="test_law.pdf",
        llm=llm,
        cache_dir=tmp_path,
    )
    assert llm.calls == 2
    assert third.profile_version == PROFILE_VERSION


def test_invalid_llm_profile_responses_raise_profiling_error(tmp_path: Path) -> None:
    content = _sample_multipage_doc()

    # Empty hierarchy and empty article patterns must fail validation
    with pytest.raises(Exception):
        DocumentProfilePayload(document_type="law", language="ar")

    # LLM error is surfaced as ProfilingError
    failing_llm = _StubLLM(RuntimeError("Invalid JSON"))
    with pytest.raises(ProfilingError):
        profile_document(content, source_file="bad.pdf", llm=failing_llm, cache_dir=tmp_path)

    # Citing an unsampled page is rejected
    bad_page_payload = DocumentProfilePayload(
        document_type="law",
        language="ar",
        article_heading_patterns=[
            {
                "pattern_name": "label_first",
                "description": "المادة",
                "format_style": "label_first",
                "examples": [{"page": 999, "example": "المادة 999"}],
                "status": "observed",
            }
        ],
    )
    with pytest.raises(ProfilingError):
        profile_document(
            content,
            source_file="bad_page.pdf",
            llm=_StubLLM(bad_page_payload),
            cache_dir=tmp_path,
        )
