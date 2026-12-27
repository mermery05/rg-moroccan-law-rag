"""Unit tests for the bounded live evaluation helpers (no network calls)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tools.evaluate_live_rag import (
    RecordingLLM,
    TokenPacer,
    estimate_prompt_tokens,
    select_live_queries,
    summarize_live_config,
    summarize_live_result,
)


def _row(query_id: str, query: str = "question") -> dict[str, Any]:
    return {
        "query_id": query_id,
        "language": "fr",
        "law": "code_travail",
        "query": query,
        "query_ar": "سؤال",
        "expected_sources": [
            {
                "document_id": "code_travail",
                "article_number": "53",
                "provision_scope": "main",
            }
        ],
    }


def test_select_live_queries_preserves_order_and_appends_control() -> None:
    natural = [_row("N002", "natural two"), _row("N031", "natural 31")]
    vocabulary = [_row("V026", "vocab 26")]

    rows = select_live_queries(
        natural,
        vocabulary,
        query_ids=("N031", "V026"),
        control_question="  Question hors corpus ?  ",
    )

    assert [row["query_id"] for row in rows] == [
        "N031",
        "V026",
        "LIVE_CONTROL_OUTSIDE",
    ]
    assert [row["dataset"] for row in rows] == [
        "natural",
        "vocabulary",
        "control",
    ]
    assert [row["is_control"] for row in rows] == [False, False, True]
    assert rows[-1]["query"] == "Question hors corpus ?"
    assert rows[-1]["expected_sources"] == []

    with pytest.raises(ValueError, match="Unknown query_id"):
        select_live_queries(natural, vocabulary, query_ids=("N999",))


def _chunk(
    *,
    chunk_id: str = "c1",
    article_number: str = "53",
    source_file: str = "code_travail.pdf",
) -> SimpleNamespace:
    return SimpleNamespace(
        chunk_id=chunk_id,
        article_number=article_number,
        source_file=source_file,
        document_id="doc",
        provision_scope="main",
    )


def test_summarize_live_result_tracks_seed_rank_grounding_and_failure() -> None:
    row = {
        **_row("N002"),
        "dataset": "natural",
        "is_control": False,
    }
    expected_chunk = _chunk()
    unrelated_chunk = _chunk(chunk_id="c0", article_number="363")
    citations = [{"article_number": "53", "chunk_ids": ["c1"]}]
    state = {
        "chunks": [expected_chunk],
        "citations": citations,
        "official_arabic_excerpt": "نص المادة 53",
        "answer": "answer",
        "evidence_status": "sufficient",
        "relevant": True,
        "confidence_score": 0.75,
    }
    failures = [{"stage": "GradeResult", "status_code": 413}]

    result = summarize_live_result(
        config_name="baseline",
        row=row,
        state=state,
        seeds=[unrelated_chunk, expected_chunk],
        failures=failures,
        llm_calls=3,
        elapsed_ms=1234,
        token_usage={
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
        },
        call_details=[{"stage": "GradeResult", "status": "ok"}],
        pacing_wait_ms=250,
    )

    assert result["seed_hit_rank"] == 2
    assert result["seed_hit_at_5"] is True
    assert result["seed_mrr"] == 0.5
    assert result["citation_grounding"] == "grounded"
    assert result["abstained"] is False
    assert result["api_failures"] == failures
    assert result["elapsed_ms"] == 1234
    assert result["token_usage"] == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
    }
    assert result["llm_call_details"] == [{"stage": "GradeResult", "status": "ok"}]
    assert result["pacing_wait_ms"] == 250
    assert result["citations"][0]["article_number"] == "53"


def test_summarize_live_result_records_control_abstention() -> None:
    row = {
        "query_id": "LIVE_CONTROL_OUTSIDE",
        "dataset": "control",
        "is_control": True,
        "language": None,
        "law": None,
        "query": "outside?",
        "expected_sources": [],
    }
    result = summarize_live_result(
        config_name="baseline",
        row=row,
        state={
            "chunks": [],
            "citations": [],
            "official_arabic_excerpt": "",
            "answer": "fallback",
            "evidence_status": "outside_corpus",
            "relevant": False,
            "confidence_score": 0.0,
        },
        seeds=[],
        failures=[],
        llm_calls=2,
        elapsed_ms=10,
    )

    assert result["is_control"] is True
    assert result["seed_hit_at_5"] is False
    assert result["abstained"] is True
    assert result["citation_grounding"] == "not_applicable"
    assert result["evidence_status"] == "outside_corpus"


def test_recording_llm_captures_http_413_before_fail_closed() -> None:
    class HTTP413(Exception):
        status_code = 413

        def __init__(self) -> None:
            super().__init__("request too large for token limit")
            self.body = {"error": {"code": "request_too_large"}}

    class Inner:
        def complete_json(self, **kwargs: Any) -> Any:
            raise HTTP413()

    class GradeResult:
        pass

    recorder = RecordingLLM(Inner())
    with pytest.raises(HTTP413):
        recorder.complete_json(
            system="s",
            user="u",
            response_model=GradeResult,
            max_tokens=10,
        )

    assert recorder.calls == 1
    assert recorder.failures == [
        {
            "stage": "GradeResult",
            "type": "HTTP413",
            "status_code": 413,
            "code": "request_too_large",
            "message": "request too large for token limit",
        }
    ]
    assert recorder.call_details[0]["stage"] == "GradeResult"
    assert recorder.call_details[0]["status"] == "error"
    assert recorder.call_details[0]["status_code"] == 413


def test_token_pacer_waits_for_rolling_itpm_window() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def _sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    pacer = TokenPacer(
        limit_tokens=100,
        window_seconds=60.0,
        clock=lambda: now[0],
        sleep=_sleep,
    )
    assert pacer.wait_for_budget(60) == 0.0
    pacer.record(60)
    now[0] = 10.0
    pacer.record(20)

    # 80 already used + 30 estimated exceeds 100; the oldest 60-token event
    # must leave the 60s window before the next request is sent.
    waited = pacer.wait_for_budget(30)

    assert waited == pytest.approx(50.05)
    assert sleeps == [pytest.approx(50.05)]
    assert pacer.wait_count == 1
    assert pacer.used_tokens() == 20
    assert pacer.wait_for_budget(80) == 0.0


def test_recording_llm_captures_provider_usage_for_pacing() -> None:
    class Inner:
        def __init__(self) -> None:
            self.last_usage: dict[str, int] | None = None

        def complete_json(self, **kwargs: Any) -> Any:
            self.last_usage = {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "total_tokens": 150,
            }
            return "ok"

    class GradeResult:
        pass

    pacer = TokenPacer(
        limit_tokens=1000,
        window_seconds=60.0,
        clock=lambda: 0.0,
        sleep=lambda _: None,
    )
    recorder = RecordingLLM(Inner(), pacer=pacer)

    assert (
        recorder.complete_json(
            system="s",
            user="u",
            response_model=GradeResult,
            max_tokens=10,
        )
        == "ok"
    )
    assert recorder.usage_summary() == {
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "total_tokens": 150,
    }
    detail = recorder.call_details[0]
    assert detail["stage"] == "GradeResult"
    assert detail["status"] == "ok"
    assert detail["usage_source"] == "provider"
    assert detail["estimated_prompt_tokens"] == estimate_prompt_tokens("s", "u")
    assert pacer.used_tokens() == 120


def _summary_row(
    *,
    control: bool = False,
    hit: bool = True,
    grounding: str = "grounded",
    abstained: bool = False,
    failures: list[dict[str, Any]] | None = None,
    elapsed_ms: int = 100,
    evidence_status: str = "sufficient",
) -> dict[str, Any]:
    return {
        "is_control": control,
        "query_id": "LIVE_CONTROL_OUTSIDE" if control else "Q",
        "seed_hit_at_5": hit,
        "seed_mrr": 1.0 if hit else 0.0,
        "citation_grounding": grounding,
        "abstained": abstained,
        "citation_count": 0 if abstained else 1,
        "api_failures": failures or [],
        "pipeline_error": None,
        "evidence_status": evidence_status,
        "llm_calls": 2,
        "token_usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
        },
        "llm_call_details": [],
        "pacing_wait_ms": 500,
        "elapsed_ms": elapsed_ms,
        "answer_preview": "preview",
    }


def test_summarize_live_config_aggregates_metrics_and_control() -> None:
    failures_413 = [{"stage": "GradeResult", "status_code": 413}]
    results = [
        _summary_row(hit=True, grounding="grounded", elapsed_ms=100),
        _summary_row(
            hit=False,
            grounding="not_applicable",
            abstained=True,
            failures=failures_413,
            elapsed_ms=300,
            evidence_status="no_match",
        ),
        _summary_row(
            control=True,
            hit=False,
            grounding="not_applicable",
            abstained=True,
            elapsed_ms=50,
            evidence_status="outside_corpus",
        ),
    ]

    summary = summarize_live_config("baseline", results)

    inside = summary["in_corpus"]
    assert inside["queries"] == 2
    assert inside["seed_hit_at_5"] == 1
    assert inside["seed_hit_at_5_rate"] == 0.5
    assert inside["seed_mrr"] == 0.5
    assert inside["grounded_citation_responses"] == 1
    assert inside["abstentions"] == 1
    assert inside["api_failed_runs"] == 1
    assert inside["http_413_runs"] == 1
    assert inside["token_usage"] == {
        "prompt_tokens": 200,
        "completion_tokens": 40,
        "total_tokens": 240,
    }
    assert inside["pacing_wait_ms"] == 1000
    assert inside["mean_latency_ms"] == 200.0
    assert inside["median_latency_ms"] == 200.0
    assert inside["max_latency_ms"] == 300
    assert inside["evidence_status_counts"] == {
        "no_match": 1,
        "sufficient": 1,
    }
    assert summary["outside_control"]["correct_abstention"] is True
    assert summary["outside_control"]["evidence_status"] == "outside_corpus"
    assert summary["outside_control"]["token_usage"]["prompt_tokens"] == 100
    assert summary["outside_control"]["pacing_wait_ms"] == 500


def test_live_eval_report_shape_when_present() -> None:
    from pathlib import Path
    import json

    path = (
        Path(__file__).resolve().parents[1]
        / "evaluation"
        / "live_rag_evaluation.json"
    )
    if not path.exists():
        pytest.skip("live evaluation report has not been generated yet")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["live_llm_calls"] is True
    config_names = [
        "baseline",
        "multi_query",
        "concept_registry",
        "concept_registry_graph",
    ]
    assert [item["name"] for item in report["configs"]] == config_names
    query_ids = report["query_ids"]
    assert query_ids[-1] == "LIVE_CONTROL_OUTSIDE"
    assert len(query_ids) == len(set(query_ids))
    assert len(report["results"]) == len(config_names) * len(query_ids)
    assert {
        (row["config"], row["query_id"]) for row in report["results"]
    } == {
        (config_name, query_id)
        for config_name in config_names
        for query_id in query_ids
    }
    assert all(
        isinstance(row["api_failures"], list)
        and "pipeline_error" in row
        and "seed_hit_at_5" in row
        and "citation_grounding" in row
        and isinstance(row["token_usage"], dict)
        and set(row["token_usage"])
        == {"prompt_tokens", "completion_tokens", "total_tokens"}
        and isinstance(row["llm_call_details"], list)
        and "pacing_wait_ms" in row
        for row in report["results"]
    )
    assert report["context_max_chunks"] == 5
    assert report["itpm_limit"] == 7000
    assert set(report["token_usage"]) == {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "llm_calls",
        "pacing_wait_seconds",
    }
    assert report["token_usage"]["prompt_tokens"] == sum(
        row["token_usage"]["prompt_tokens"] for row in report["results"]
    )
    for name in config_names:
        summary = report["summary"][name]
        assert summary["in_corpus"]["queries"] == len(query_ids) - 1
        assert "token_usage" in summary["in_corpus"]
        assert "pacing_wait_ms" in summary["in_corpus"]
        control = summary["outside_control"]
        assert control is not None
        assert control["query_id"] == "LIVE_CONTROL_OUTSIDE"
        assert isinstance(control["correct_abstention"], bool)
        assert "token_usage" in control
        assert "pacing_wait_ms" in control
