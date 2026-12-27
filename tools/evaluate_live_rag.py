"""Bounded live analyzer + answer-generation evaluation across runtime configs.

Runs the real ``MoroccanLawRAG`` pipeline (Groq analyzer, grader, generator)
for a small explicit query sample and one outside-corpus control under four
configurations:
  baseline, multi_query, concept_registry, concept_registry_graph.

The evaluator records seed Hit@5/MRR, citation grounding, abstention and
evidence status, latency, and caught API/pipeline failures. It does not alter
the API response contract or production retrieval code.

Usage:
    python tools/evaluate_live_rag.py
    python tools/evaluate_live_rag.py --query-ids N031,V026,N025
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.rag.graph import MoroccanLawRAG
from src.rag.llm import GroqLLM
from src.rag.retriever import HybridRetriever, RetrievedChunk
from tools.evaluate_retrieval_mvp import (
    DEFAULT_QUERIES,
    load_queries,
    matches_expected,
)

DEFAULT_VOCABULARY = (
    PROJECT_ROOT / "evaluation" / "retrieval_vocabulary_queries.jsonl"
)
DEFAULT_JSON_OUT = PROJECT_ROOT / "evaluation" / "live_rag_evaluation.json"
DEFAULT_QUERY_IDS = ("N031", "V026", "N025")
DEFAULT_CONTROL_ID = "LIVE_CONTROL_OUTSIDE"
DEFAULT_CONTROL_QUESTION = (
    "Quel est le montant de la taxe foncière annuelle au Maroc ?"
)
DEFAULT_ITPM_LIMIT = 7000
DEFAULT_PACING_WINDOW_SECONDS = 61.0

_TOKEN_ENCODER: Any | None = None
_TOKEN_ENCODER_LOADED = False


def estimate_prompt_tokens(system: str, user: str) -> int:
    """Estimate input tokens for pacing without making a Groq request.

    Uses ``cl100k_base`` when available (conservative relative to Qwen's
    tokenizer here); otherwise falls back to a conservative UTF-8 byte count.
    """

    global _TOKEN_ENCODER, _TOKEN_ENCODER_LOADED
    if not _TOKEN_ENCODER_LOADED:
        _TOKEN_ENCODER_LOADED = True
        try:
            import tiktoken

            _TOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TOKEN_ENCODER = None
    if _TOKEN_ENCODER is not None:
        return (
            len(_TOKEN_ENCODER.encode(system))
            + len(_TOKEN_ENCODER.encode(user))
            + 8
        )
    raw = system + "\n" + user
    return max(32, len(raw.encode("utf-8")) // 3 + 16)


@dataclass
class TokenPacer:
    """Sliding-window input-token pacer for Groq ITPM limits."""

    limit_tokens: int = DEFAULT_ITPM_LIMIT
    window_seconds: float = DEFAULT_PACING_WINDOW_SECONDS
    safety_tokens: int = 0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    on_wait: Callable[[float, int, int], None] | None = None
    _events: deque[tuple[float, int]] = field(default_factory=deque)
    wait_count: int = 0
    total_wait_seconds: float = 0.0

    def _prune(self, now: float) -> None:
        while (
            self._events
            and now - self._events[0][0] >= self.window_seconds
        ):
            self._events.popleft()

    def used_tokens(self) -> int:
        self._prune(self.clock())
        return sum(tokens for _, tokens in self._events)

    def record(self, tokens: int, *, timestamp: float | None = None) -> None:
        amount = max(0, int(tokens))
        if amount <= 0:
            return
        when = self.clock() if timestamp is None else timestamp
        self._events.append((when, amount))

    def wait_for_budget(self, estimated_tokens: int) -> float:
        """Sleep until the next request fits the rolling ITPM window."""

        estimate = max(1, int(estimated_tokens))
        budget = self.limit_tokens - self.safety_tokens
        waited = 0.0
        while True:
            now = self.clock()
            self._prune(now)
            used = sum(tokens for _, tokens in self._events)
            if used + estimate <= budget or not self._events:
                self.total_wait_seconds += waited
                return waited
            needed = used + estimate - budget
            freed = 0
            wake_at = self._events[-1][0] + self.window_seconds
            for timestamp, tokens in self._events:
                freed += tokens
                if freed >= needed:
                    wake_at = timestamp + self.window_seconds
                    break
            delay = max(0.05, wake_at - now) + 0.05
            if self.on_wait is not None:
                self.on_wait(delay, used, estimate)
            self.sleep(delay)
            self.wait_count += 1
            waited += delay


@dataclass(frozen=True, slots=True)
class LiveConfig:
    name: str
    flags: dict[str, bool]


LIVE_CONFIGS: tuple[LiveConfig, ...] = (
    LiveConfig("baseline", {}),
    LiveConfig("multi_query", {"rag_enable_multi_query": True}),
    LiveConfig(
        "concept_registry", {"rag_enable_concept_registry": True}
    ),
    LiveConfig(
        "concept_registry_graph",
        {
            "rag_enable_concept_registry": True,
            "rag_enable_concept_graph": True,
        },
    ),
)


def _status_code(exc: BaseException) -> int | None:
    status_code = getattr(exc, "status_code", None)
    if status_code is not None:
        return status_code
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None)


def _error_info(exc: BaseException, *, stage: str) -> dict[str, Any]:
    status_code = _status_code(exc)
    code = None
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            code = error.get("code")
        if code is None:
            code = body.get("code")
    message = " ".join(str(exc).split())[:400]
    return {
        "stage": stage,
        "type": type(exc).__name__,
        "status_code": status_code,
        "code": code,
        "message": message,
    }


class RecordingLLM:
    """Delegate to GroqLLM while recording real API failures before fail-closed.

    Also paces real requests against the Groq ITPM window and records exact
    provider token usage when available.
    """

    def __init__(self, inner: Any, pacer: TokenPacer | None = None) -> None:
        self.inner = inner
        self.pacer = pacer or TokenPacer()
        self.failures: list[dict[str, Any]] = []
        self.calls = 0
        self.call_details: list[dict[str, Any]] = []
        self.pacing_wait_seconds = 0.0

    def reset(self) -> None:
        self.failures = []
        self.calls = 0
        self.call_details = []
        self.pacing_wait_seconds = 0.0

    @staticmethod
    def _provider_usage(inner: Any) -> dict[str, int] | None:
        raw = getattr(inner, "last_usage", None)
        if not isinstance(raw, dict):
            return None
        return {
            "prompt_tokens": int(raw.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(raw.get("completion_tokens", 0) or 0),
            "total_tokens": int(raw.get("total_tokens", 0) or 0),
        }

    def usage_summary(self) -> dict[str, int]:
        return {
            "prompt_tokens": sum(
                int(item.get("prompt_tokens", 0) or 0)
                for item in self.call_details
            ),
            "completion_tokens": sum(
                int(item.get("completion_tokens", 0) or 0)
                for item in self.call_details
            ),
            "total_tokens": sum(
                int(item.get("total_tokens", 0) or 0)
                for item in self.call_details
            ),
        }

    def complete_json(self, **kwargs: Any) -> Any:
        self.calls += 1
        stage = getattr(kwargs.get("response_model"), "__name__", "unknown")
        estimate = estimate_prompt_tokens(
            str(kwargs.get("system") or ""),
            str(kwargs.get("user") or ""),
        )
        waited = self.pacer.wait_for_budget(estimate)
        self.pacing_wait_seconds += waited
        started_at = time.perf_counter()
        try:
            result = self.inner.complete_json(**kwargs)
        except Exception as exc:
            usage = self._provider_usage(self.inner)
            if usage is not None:
                self.pacer.record(usage["prompt_tokens"])
            self.failures.append(_error_info(exc, stage=stage))
            self.call_details.append(
                {
                    "stage": stage,
                    "status": "error",
                    "status_code": _status_code(exc),
                    "prompt_tokens": (
                        usage["prompt_tokens"] if usage is not None else 0
                    ),
                    "completion_tokens": (
                        usage["completion_tokens"] if usage is not None else 0
                    ),
                    "total_tokens": (
                        usage["total_tokens"] if usage is not None else 0
                    ),
                    "estimated_prompt_tokens": estimate,
                    "usage_source": (
                        "provider" if usage is not None else "none"
                    ),
                    "pacing_wait_ms": int(round(waited * 1000)),
                    "elapsed_ms": int(
                        (time.perf_counter() - started_at) * 1000
                    ),
                }
            )
            raise
        usage = self._provider_usage(self.inner)
        if usage is None:
            usage = {
                "prompt_tokens": estimate,
                "completion_tokens": 0,
                "total_tokens": estimate,
            }
            usage_source = "estimated"
        else:
            usage_source = "provider"
        self.pacer.record(usage["prompt_tokens"])
        self.call_details.append(
            {
                "stage": stage,
                "status": "ok",
                "status_code": None,
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "total_tokens": usage["total_tokens"],
                "estimated_prompt_tokens": estimate,
                "usage_source": usage_source,
                "pacing_wait_ms": int(round(waited * 1000)),
                "elapsed_ms": int((time.perf_counter() - started_at) * 1000),
            }
        )
        return result


class RecordingRetriever:
    """Delegate to HybridRetriever and retain the exact pre-expansion seeds."""

    def __init__(self, inner: HybridRetriever) -> None:
        self.inner = inner
        self.seeds: list[RetrievedChunk] = []

    def retrieve(
        self,
        query_ar: str,
        *,
        law_name: str | None = None,
        article_number: str | None = None,
    ) -> list[RetrievedChunk]:
        seeds = self.inner.retrieve(
            query_ar, law_name=law_name, article_number=article_number
        )
        self.seeds = list(seeds)
        return seeds

    def retrieve_multi_query(
        self,
        query_ar: str,
        alternative_query_ar: str | None = None,
        *,
        law_name: str | None = None,
        article_number: str | None = None,
    ) -> list[RetrievedChunk]:
        seeds = self.inner.retrieve_multi_query(
            query_ar,
            alternative_query_ar,
            law_name=law_name,
            article_number=article_number,
        )
        self.seeds = list(seeds)
        return seeds

    def expand_provision_context(
        self,
        seeds: Sequence[RetrievedChunk],
        *,
        max_chunks: int | None = None,
    ) -> list[RetrievedChunk]:
        self.seeds = list(seeds)
        return self.inner.expand_provision_context(
            seeds, max_chunks=max_chunks
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def select_live_queries(
    natural: list[dict[str, Any]],
    vocabulary: list[dict[str, Any]],
    *,
    query_ids: Sequence[str] = DEFAULT_QUERY_IDS,
    control_question: str = DEFAULT_CONTROL_QUESTION,
) -> list[dict[str, Any]]:
    """Select explicit dataset rows in order, then append one control row."""

    pools: dict[str, tuple[str, dict[str, Any]]] = {}
    for row in natural:
        pools[row["query_id"]] = ("natural", row)
    for row in vocabulary:
        pools[row["query_id"]] = ("vocabulary", row)
    selected: list[dict[str, Any]] = []
    for query_id in query_ids:
        if query_id not in pools:
            raise ValueError(f"Unknown query_id: {query_id!r}")
        dataset, row = pools[query_id]
        selected.append(
            {
                **row,
                "dataset": dataset,
                "is_control": False,
            }
        )
    selected.append(
        {
            "query_id": DEFAULT_CONTROL_ID,
            "dataset": "control",
            "language": None,
            "law": None,
            "query": control_question.strip(),
            "query_ar": "",
            "expected_sources": [],
            "is_control": True,
        }
    )
    return selected


def _seed_rank(
    seeds: Sequence[RetrievedChunk], expected_sources: Sequence[dict[str, Any]]
) -> int | None:
    if not expected_sources:
        return None
    for rank, chunk in enumerate(seeds, start=1):
        if any(matches_expected(chunk, item) for item in expected_sources):
            return rank
    return None


def _citation_grounding(
    citations: Sequence[dict[str, Any]],
    chunks: Sequence[RetrievedChunk],
    official_excerpt: str,
) -> str:
    if not citations:
        return "not_applicable"
    chunk_ids = {chunk.chunk_id for chunk in chunks if chunk.chunk_id}
    cited_ids = [
        str(chunk_id)
        for citation in citations
        for chunk_id in (citation.get("chunk_ids") or [])
    ]
    if (
        not cited_ids
        or not set(cited_ids).issubset(chunk_ids)
        or not str(official_excerpt or "").strip()
    ):
        return "ungrounded"
    return "grounded"


def summarize_live_result(
    *,
    config_name: str,
    row: dict[str, Any],
    state: dict[str, Any],
    seeds: Sequence[RetrievedChunk],
    failures: Sequence[dict[str, Any]],
    llm_calls: int,
    elapsed_ms: int,
    pipeline_error: dict[str, Any] | None = None,
    token_usage: dict[str, int] | None = None,
    call_details: Sequence[dict[str, Any]] | None = None,
    pacing_wait_ms: int = 0,
) -> dict[str, Any]:
    """Turn one live graph invocation into an auditable result row."""

    expected = row.get("expected_sources") or []
    is_control = bool(row.get("is_control"))
    rank = _seed_rank(seeds, expected)
    if expected:
        hit_at_5 = rank is not None and rank <= 5
        seed_mrr = round(1.0 / rank, 6) if rank is not None else 0.0
    else:
        hit_at_5 = False
        seed_mrr = 0.0
    citations = list(state.get("citations") or [])
    chunks = list(state.get("chunks") or [])
    excerpt = str(state.get("official_arabic_excerpt") or "")
    grounding = _citation_grounding(citations, chunks, excerpt)
    status = (
        pipeline_error["type"]
        if pipeline_error is not None
        else str(state.get("evidence_status") or "unavailable")
    )
    answer = str(state.get("answer") or "")
    return {
        "config": config_name,
        "query_id": row["query_id"],
        "dataset": row.get("dataset", "control" if is_control else "natural"),
        "is_control": is_control,
        "language": row.get("language"),
        "law": row.get("law"),
        "query": row["query"],
        "expected_article": (
            expected[0].get("article_number") if expected else None
        ),
        "expected_document_id": (
            expected[0].get("document_id") if expected else None
        ),
        "seed_hit_rank": rank,
        "seed_hit_at_5": hit_at_5,
        "seed_mrr": seed_mrr,
        "seed_count": len(seeds),
        "seed_top5_articles": [
            chunk.article_number or None for chunk in seeds[:5]
        ],
        "evidence_status": status,
        "relevant": bool(state.get("relevant")),
        "abstained": len(citations) == 0,
        "citation_count": len(citations),
        "citations": [
            {
                "article_number": citation.get("article_number"),
                "citation_label": citation.get("citation_label"),
                "law_name_ar": citation.get("law_name_ar"),
            }
            for citation in citations
        ],
        "citation_grounding": grounding,
        "confidence_score": float(state.get("confidence_score") or 0.0),
        "answer_chars": len(answer),
        "answer_preview": answer[:400],
        "official_excerpt_chars": len(excerpt),
        "llm_calls": llm_calls,
        "token_usage": dict(
            token_usage
            or {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        ),
        "llm_call_details": list(call_details or []),
        "pacing_wait_ms": int(pacing_wait_ms),
        "elapsed_ms": int(elapsed_ms),
        "api_failures": list(failures),
        "pipeline_error": pipeline_error,
    }


def _run_one(
    *,
    config_name: str,
    rag: Any,
    retriever: RecordingRetriever,
    recorder: RecordingLLM,
    row: dict[str, Any],
) -> dict[str, Any]:
    retriever.seeds = []
    recorder.reset()
    started_at = time.perf_counter()
    pipeline_error: dict[str, Any] | None = None
    state: dict[str, Any] = {}
    try:
        state = rag._graph.invoke(
            {
                "question": row["query"],
                "started_at": started_at,
            }
        )
    except Exception as exc:
        pipeline_error = _error_info(exc, stage="pipeline")
    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
    return summarize_live_result(
        config_name=config_name,
        row=row,
        state=state,
        seeds=retriever.seeds,
        failures=recorder.failures,
        llm_calls=recorder.calls,
        elapsed_ms=elapsed_ms,
        pipeline_error=pipeline_error,
        token_usage=recorder.usage_summary(),
        call_details=recorder.call_details,
        pacing_wait_ms=int(round(recorder.pacing_wait_seconds * 1000)),
    )


def _latency_summary(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    latencies = [int(result["elapsed_ms"]) for result in results]
    if not latencies:
        return {
            "mean_latency_ms": 0,
            "median_latency_ms": 0,
            "max_latency_ms": 0,
        }
    return {
        "mean_latency_ms": round(statistics.mean(latencies), 1),
        "median_latency_ms": round(statistics.median(latencies), 1),
        "max_latency_ms": max(latencies),
    }


def _sum_token_usage(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {
        key: sum(
            int((row.get("token_usage") or {}).get(key, 0) or 0)
            for row in rows
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }


def summarize_live_config(
    config_name: str, results: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Aggregate one configuration's in-corpus rows and control."""

    in_corpus = [row for row in results if not row["is_control"]]
    control_rows = [row for row in results if row["is_control"]]
    total = len(in_corpus)
    seed_hits = sum(bool(row["seed_hit_at_5"]) for row in in_corpus)
    grounded = sum(
        row["citation_grounding"] == "grounded" for row in in_corpus
    )
    failed_runs = sum(
        bool(row["api_failures"] or row["pipeline_error"])
        for row in in_corpus
    )
    http_413_runs = sum(
        any(
            failure.get("status_code") == 413
            for failure in row["api_failures"]
        )
        for row in in_corpus
    )
    severity = Counter(
        row["evidence_status"] for row in in_corpus
    )
    control = control_rows[0] if control_rows else None
    summary: dict[str, Any] = {
        "config": config_name,
        "in_corpus": {
            "queries": total,
            "seed_hit_at_5": seed_hits,
            "seed_hit_at_5_rate": round(seed_hits / total, 6) if total else 0.0,
            "seed_mrr": round(
                sum(float(row["seed_mrr"]) for row in in_corpus) / total, 6
            )
            if total
            else 0.0,
            "grounded_citation_responses": grounded,
            "grounded_citation_response_rate": (
                round(grounded / total, 6) if total else 0.0
            ),
            "abstentions": sum(bool(row["abstained"]) for row in in_corpus),
            "api_failed_runs": failed_runs,
            "http_413_runs": http_413_runs,
            "evidence_status_counts": dict(sorted(severity.items())),
            "llm_calls": sum(int(row["llm_calls"]) for row in in_corpus),
            "token_usage": _sum_token_usage(in_corpus),
            "pacing_wait_ms": sum(
                int(row.get("pacing_wait_ms") or 0) for row in in_corpus
            ),
            **_latency_summary(in_corpus),
        },
        "outside_control": None,
    }
    if control is not None:
        control_failed = bool(control["api_failures"] or control["pipeline_error"])
        summary["outside_control"] = {
            "query_id": control["query_id"],
            "abstained": control["abstained"],
            "evidence_status": control["evidence_status"],
            "citation_count": control["citation_count"],
            "correct_abstention": (
                control["abstained"]
                and control["evidence_status"] == "outside_corpus"
                and not control_failed
            ),
            "api_failures": control["api_failures"],
            "pipeline_error": control["pipeline_error"],
            "llm_calls": control["llm_calls"],
            "token_usage": dict(
                control.get("token_usage")
                or {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
            ),
            "pacing_wait_ms": int(control.get("pacing_wait_ms") or 0),
            "elapsed_ms": control["elapsed_ms"],
            "answer_preview": control["answer_preview"],
        }
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python tools/evaluate_live_rag.py",
        description=(
            "Bounded live Groq analyzer + answer-generation evaluation."
        ),
    )
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--vocabulary", type=Path, default=DEFAULT_VOCABULARY)
    parser.add_argument(
        "--query-ids",
        default=",".join(DEFAULT_QUERY_IDS),
        help="Comma-separated natural/vocabulary query IDs in run order.",
    )
    parser.add_argument(
        "--control-question", default=DEFAULT_CONTROL_QUESTION
    )
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument(
        "--itpm-limit",
        type=int,
        default=DEFAULT_ITPM_LIMIT,
        help="Groq input-tokens-per-minute limit used for pacing.",
    )
    parser.add_argument(
        "--pacing-window-seconds",
        type=float,
        default=DEFAULT_PACING_WINDOW_SECONDS,
        help="Sliding window in seconds for ITPM pacing.",
    )
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    query_ids = [
        item.strip() for item in args.query_ids.split(",") if item.strip()
    ]
    if not query_ids:
        raise SystemExit("At least one query ID is required.")
    natural = load_queries(args.queries)
    vocabulary = load_queries(args.vocabulary)
    rows = select_live_queries(
        natural,
        vocabulary,
        query_ids=query_ids,
        control_question=args.control_question,
    )

    base_settings = get_settings()
    if not base_settings.groq_api_key:
        raise SystemExit("GROQ_API_KEY is required for live evaluation.")
    shared_retriever = HybridRetriever(base_settings)
    inner_llm = GroqLLM(base_settings)

    def _log_pace(wait: float, used: int, estimate: int) -> None:
        print(
            f"  pacing: sleeping {wait:.1f}s "
            f"(used={used}, next_est={estimate}, limit={args.itpm_limit})",
            flush=True,
        )

    pacer = TokenPacer(
        limit_tokens=args.itpm_limit,
        window_seconds=args.pacing_window_seconds,
        on_wait=_log_pace,
    )
    recorder = RecordingLLM(inner_llm, pacer=pacer)
    started_at = time.perf_counter()

    print(
        f"Live evaluation: model={base_settings.groq_model} "
        f"context_max_chunks={base_settings.rag_context_max_chunks} "
        f"itpm_limit={args.itpm_limit} "
        f"queries={[row['query_id'] for row in rows]} "
        f"configs={[config.name for config in LIVE_CONFIGS]}",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for config in LIVE_CONFIGS:
        config_settings = base_settings.model_copy(
            update=dict(config.flags)
        )
        retriever = RecordingRetriever(shared_retriever)
        rag = MoroccanLawRAG(
            config_settings,
            retriever=retriever,  # type: ignore[arg-type]
            llm=recorder,  # type: ignore[arg-type]
        )
        config_results: list[dict[str, Any]] = []
        for row in rows:
            result = _run_one(
                config_name=config.name,
                rag=rag,
                retriever=retriever,
                recorder=recorder,
                row=row,
            )
            config_results.append(result)
            results.append(result)
            failures = [
                (
                    f"{item['stage']}:"
                    f"{item.get('status_code') or item['type']}"
                )
                for item in result["api_failures"]
            ]
            print(
                f"[{config.name}] {row['query_id']}: "
                f"seed_hit@5={result['seed_hit_at_5']} "
                f"rank={result['seed_hit_rank']} "
                f"status={result['evidence_status']} "
                f"citations={result['citation_count']} "
                f"grounding={result['citation_grounding']} "
                f"tokens={result['token_usage']['prompt_tokens']}p/"
                f"{result['token_usage']['completion_tokens']}c "
                f"paced_ms={result['pacing_wait_ms']} "
                f"latency_ms={result['elapsed_ms']} "
                f"failures={failures}",
                flush=True,
            )
        summaries[config.name] = summarize_live_config(
            config.name, config_results
        )

    total_usage = _sum_token_usage(results)
    report = {
        "evaluated_on": date.today().isoformat(),
        "model": base_settings.groq_model,
        "qdrant_collection": base_settings.qdrant_collection,
        "context_max_chunks": base_settings.rag_context_max_chunks,
        "itpm_limit": args.itpm_limit,
        "pacing_window_seconds": args.pacing_window_seconds,
        "query_ids": [row["query_id"] for row in rows],
        "outside_control_question": args.control_question,
        "live_llm_calls": True,
        "elapsed_seconds": round(time.perf_counter() - started_at, 2),
        "token_usage": {
            **total_usage,
            "llm_calls": sum(int(row["llm_calls"]) for row in results),
            "pacing_wait_seconds": round(
                sum(
                    int(row.get("pacing_wait_ms") or 0) for row in results
                )
                / 1000.0,
                2,
            ),
        },
        "configs": [
            {"name": config.name, "flags": config.flags}
            for config in LIVE_CONFIGS
        ],
        "summary": summaries,
        "results": results,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("=" * 92)
    for name, summary in summaries.items():
        inside = summary["in_corpus"]
        control = summary["outside_control"] or {}
        print(
            f"{name}: seed hit@5={inside['seed_hit_at_5']}/"
            f"{inside['queries']} MRR={inside['seed_mrr']} "
            f"grounded={inside['grounded_citation_responses']}/"
            f"{inside['queries']} "
            f"api_failed={inside['api_failed_runs']} "
            f"413={inside['http_413_runs']} "
            f"tokens={inside['token_usage']['prompt_tokens']}p/"
            f"{inside['token_usage']['completion_tokens']}c "
            f"mean_ms={inside['mean_latency_ms']} "
            f"control_ok={control.get('correct_abstention')} "
            f"control_status={control.get('evidence_status')}"
        )
    print(f"token_usage={report['token_usage']}")
    print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
