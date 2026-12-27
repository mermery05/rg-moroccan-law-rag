"""Evaluate the Stage 1 concept registry without any LLM/Groq calls.

Each registry entry is evaluated on vocabulary rows that trigger it through
one of its aliases. The baseline is the curated natural Arabic query; the
expanded run appends only that entry's canonical corpus-attested phrase.
Combined approved-only configurations are then evaluated on the vocabulary
set and on the 31-query natural dataset as a Hit@5 regression guard.

Usage:
    python tools/evaluate_concept_registry.py
    python tools/evaluate_concept_registry.py --apply-decisions
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.arabic_text import normalize_arabic
from src.config import get_settings
from src.rag.concepts import (
    ConceptEntry,
    ConceptRegistry,
    concept_canonical_terms,
    load_concept_registry,
    match_concepts,
)
from src.rag.retriever import HybridRetriever, RetrievedChunk
from tools.evaluate_retrieval_mvp import (
    DEFAULT_QUERIES,
    _aggregate,
    _groups,
    _retrieve_candidates,
    load_queries,
    query_metrics,
)

DEFAULT_VOCABULARY = PROJECT_ROOT / "evaluation" / "retrieval_vocabulary_queries.jsonl"
DEFAULT_REGISTRY = PROJECT_ROOT / "src" / "rag" / "concept_registry.v1.json"
DEFAULT_JSON_OUT = PROJECT_ROOT / "evaluation" / "concept_registry_evaluation.json"

_METRIC_KEYS = (
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "mrr",
    "ndcg_at_5",
    "context_precision_at_5",
    "provision_coverage_at_5",
)


def _metric_bundle(raw: dict[str, Any]) -> dict[str, Any]:
    count = int(raw.get("queries") or 0)

    def rate(key: str) -> float:
        return round(float(raw.get(key) or 0.0) / count, 6) if count else 0.0

    bundle: dict[str, Any] = {
        "queries": count,
        "hit_at_1": int(raw.get("hit_at_1") or 0),
        "hit_at_1_rate": rate("hit_at_1"),
        "hit_at_3": int(raw.get("hit_at_3") or 0),
        "hit_at_3_rate": rate("hit_at_3"),
        "hit_at_5": int(raw.get("hit_at_5") or 0),
        "hit_at_5_rate": rate("hit_at_5"),
        "mrr": round(float(raw.get("mrr") or 0.0), 6),
        "ndcg_at_5": round(float(raw.get("ndcg_at_5") or 0.0), 6),
        "context_precision_at_5": round(
            float(raw.get("context_precision_at_5") or 0.0), 6
        ),
        "provision_coverage_at_5": round(
            float(raw.get("provision_coverage_at_5") or 0.0), 6
        ),
    }
    return bundle


def _deltas(
    baseline: dict[str, Any], expanded: dict[str, Any]
) -> dict[str, Any]:
    return {
        "hit_at_1": int(expanded["hit_at_1"]) - int(baseline["hit_at_1"]),
        "hit_at_1_rate": round(
            float(expanded["hit_at_1_rate"])
            - float(baseline["hit_at_1_rate"]),
            6,
        ),
        "hit_at_3": int(expanded["hit_at_3"]) - int(baseline["hit_at_3"]),
        "hit_at_5": int(expanded["hit_at_5"]) - int(baseline["hit_at_5"]),
        "hit_at_5_rate": round(
            float(expanded["hit_at_5_rate"])
            - float(baseline["hit_at_5_rate"]),
            6,
        ),
        "mrr": round(float(expanded["mrr"]) - float(baseline["mrr"]), 6),
        "ndcg_at_5": round(
            float(expanded["ndcg_at_5"]) - float(baseline["ndcg_at_5"]), 6
        ),
    }


def gate_entry_decision(
    *,
    triggered_query_ids: Sequence[str],
    baseline: dict[str, Any] | None,
    expanded: dict[str, Any] | None,
    evaluated_on: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Apply the Stage 1 gate and return ``(status, decision)``.

    Approve only when at least one vocabulary row triggers the entry, Hit@5
    does not regress, and Hit@5 count or MRR improves measurably. A Hit@5
    regression rejects the entry; a triggered but neutral entry stays a
    candidate.
    """

    evaluated_on = evaluated_on or date.today().isoformat()
    triggered = list(triggered_query_ids)
    decision: dict[str, Any] = {
        "reason": "",
        "evaluated_on": evaluated_on,
        "triggered_query_ids": triggered,
        "baseline": baseline,
        "expanded": expanded,
        "deltas": None,
    }
    if not triggered:
        decision["reason"] = (
            "No vocabulary query triggers this concept through its aliases; "
            "kept as candidate with no retrieval evidence."
        )
        return "candidate", decision
    if baseline is None or expanded is None:
        raise ValueError("Triggered entries require baseline and expanded metrics.")
    decision["deltas"] = _deltas(baseline, expanded)
    deltas = decision["deltas"]
    if deltas["hit_at_5"] < 0:
        decision["reason"] = (
            "Rejected: Hit@5 regressed by "
            f"{abs(deltas['hit_at_5'])} row(s) on triggered vocabulary rows."
        )
        return "rejected", decision
    if deltas["hit_at_5"] > 0 or deltas["mrr"] > 0:
        parts = []
        if deltas["hit_at_5"] > 0:
            parts.append(f"Hit@5 improved by {deltas['hit_at_5']} row(s)")
        if deltas["mrr"] > 0:
            parts.append(f"MRR improved by {deltas['mrr']:.6f}")
        decision["reason"] = (
            "Approved: " + " and ".join(parts) + " with no Hit@5 regression."
        )
        return "approved", decision
    decision["reason"] = (
        "Neutral: no Hit@5 or MRR improvement on triggered vocabulary rows; "
        "kept as candidate."
    )
    return "candidate", decision


def _with_proposed_statuses(
    registry: ConceptRegistry,
    proposals: dict[str, str],
    decisions: dict[str, dict[str, Any]],
) -> ConceptRegistry:
    entries: list[ConceptEntry] = []
    for entry in registry.entries:
        entries.append(
            replace(
                entry,
                status=proposals.get(entry.concept_id, entry.status),
                decision=decisions.get(entry.concept_id, entry.decision),
            )
        )
    return replace(registry, entries=tuple(entries))


def _append_terms(query: str, terms: Iterable[str]) -> tuple[str, list[str]]:
    normalized_query = normalize_arabic(query)
    added: list[str] = []
    seen: set[str] = set()
    for term in terms:
        normalized = normalize_arabic(term)
        if (
            not normalized
            or normalized in normalized_query
            or normalized in seen
        ):
            continue
        seen.add(normalized)
        added.append(term)
    if not added:
        return query, []
    return f"{query} {' '.join(added)}", added


def _runtime_expansion(
    row: dict[str, Any], registry: ConceptRegistry
) -> tuple[str, list[str], list[str]]:
    """Mimic runtime retrieval: match original question and Arabic query."""

    matches: list[Any] = []
    concept_ids: list[str] = []
    for text in (row["query"], row["query_ar"]):
        for match in match_concepts(
            text, registry, laws=[row["law"]]
        ):
            matches.append(match)
            if match.concept_id not in concept_ids:
                concept_ids.append(match.concept_id)
    expanded, added = _append_terms(
        row["query_ar"], concept_canonical_terms(matches)
    )
    return expanded, added, concept_ids


class _LocalEvaluator:
    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever
        self._candidate_cache: dict[str, list[RetrievedChunk]] = {}
        self._query_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def metrics(self, row: dict[str, Any], query: str) -> dict[str, Any]:
        key = (row["query_id"], query)
        cached = self._query_cache.get(key)
        if cached is not None:
            return cached
        candidates = _retrieve_candidates(
            self.retriever, query, self._candidate_cache
        )
        seeds = self.retriever._rerank(query, candidates)
        # Concept gating uses ranking metrics computed from the five returned
        # seeds. Provision-context expansion is intentionally skipped: it is
        # unchanged by this ablation and would add slow Qdrant scrolls.
        metrics = query_metrics(
            seeds, seeds, row.get("expected_sources") or []
        )
        self._query_cache[key] = metrics
        return metrics


def _rows_to_bundle(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return _metric_bundle(_aggregate(rows))


def _groups_to_bundle(rows: list[dict[str, Any]]) -> dict[str, Any]:
    raw = _groups(rows)
    return {
        field: {
            value: _metric_bundle(group_metrics)
            for value, group_metrics in values.items()
        }
        for field, values in raw.items()
    }


def _combined_config(
    rows: list[dict[str, Any]],
    registry: ConceptRegistry,
    evaluator: _LocalEvaluator,
) -> dict[str, Any]:
    baseline_rows: list[dict[str, Any]] = []
    expanded_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    for row in rows:
        base_query = row["query_ar"]
        expanded_query, added, concept_ids = _runtime_expansion(row, registry)
        base_metrics = evaluator.metrics(row, base_query)
        exp_metrics = evaluator.metrics(row, expanded_query)
        context = {
            "query_id": row["query_id"],
            "language": row["language"],
            "query_type": row["query_type"],
            "perspective": row["perspective"],
            "law": row["law"],
        }
        baseline_rows.append({**context, **base_metrics})
        expanded_rows.append({**context, **exp_metrics})
        base_bundle = _metric_bundle(_aggregate([{**context, **base_metrics}]))
        exp_bundle = _metric_bundle(_aggregate([{**context, **exp_metrics}]))
        query_rows.append(
            {
                "query_id": row["query_id"],
                "law": row["law"],
                "language": row["language"],
                "query_ar": base_query,
                "expanded_query_ar": expanded_query,
                "concept_ids": concept_ids,
                "added_terms": added,
                "baseline": base_bundle,
                "expanded": exp_bundle,
                "deltas": _deltas(base_bundle, exp_bundle),
            }
        )
    base_bundle = _rows_to_bundle(baseline_rows)
    exp_bundle = _rows_to_bundle(expanded_rows)
    regressions = [
        item["query_id"]
        for item in query_rows
        if item["baseline"]["hit_at_5"] and not item["expanded"]["hit_at_5"]
    ]
    return {
        "baseline": base_bundle,
        "expanded": exp_bundle,
        "deltas": _deltas(base_bundle, exp_bundle),
        "hit_at_5_regressions": regressions,
        "groups": {
            "baseline": _groups_to_bundle(baseline_rows),
            "expanded": _groups_to_bundle(expanded_rows),
        },
        "queries": query_rows,
    }


def evaluate_registry(
    retriever: HybridRetriever,
    vocabulary: list[dict[str, Any]],
    natural: list[dict[str, Any]],
    registry: ConceptRegistry,
    *,
    evaluated_on: str | None = None,
) -> dict[str, Any]:
    """Run per-entry evaluation and combined approved-only configurations."""

    evaluator = _LocalEvaluator(retriever)
    proposals: dict[str, str] = {}
    decisions: dict[str, dict[str, Any]] = {}
    entry_reports: dict[str, Any] = {}

    # Precompute which vocabulary rows trigger each entry (original query or
    # curated baseline Arabic query), independent of registry status.
    triggered_by_entry: dict[str, list[tuple[dict[str, Any], list[str]]]] = {
        entry.concept_id: [] for entry in registry.entries
    }
    for row in vocabulary:
        matches_by_id: dict[str, list[dict[str, Any]]] = {}
        for field in ("query", "query_ar"):
            for match in match_concepts(
                row[field], registry, laws=[row["law"]], statuses=None
            ):
                bucket = matches_by_id.setdefault(match.concept_id, [])
                bucket.append(
                    {
                        "field": field,
                        "aliases": [
                            alias.text for alias in match.matched_aliases
                        ],
                    }
                )
        for concept_id, match_details in matches_by_id.items():
            if concept_id in triggered_by_entry:
                triggered_by_entry[concept_id].append((row, match_details))

    for index, entry in enumerate(registry.entries, start=1):
        triggered = triggered_by_entry[entry.concept_id]
        triggered_ids = [row["query_id"] for row, _ in triggered]
        baseline_rows: list[dict[str, Any]] = []
        expanded_rows: list[dict[str, Any]] = []
        trigger_details: list[dict[str, Any]] = []
        for row, match_details in triggered:
            base_query = row["query_ar"]
            expanded_query, added = _append_terms(
                base_query, [entry.canonical_ar]
            )
            base_metrics = evaluator.metrics(row, base_query)
            exp_metrics = evaluator.metrics(row, expanded_query)
            baseline_rows.append(base_metrics)
            expanded_rows.append(exp_metrics)
            trigger_details.append(
                {
                    "query_id": row["query_id"],
                    "matched_on": match_details,
                    "added_terms": added,
                    "baseline_hit_at_5": bool(base_metrics["hit_at_5"]),
                    "expanded_hit_at_5": bool(exp_metrics["hit_at_5"]),
                    "baseline_rank": base_metrics["matched_rank"],
                    "expanded_rank": exp_metrics["matched_rank"],
                }
            )
        baseline_bundle = (
            _rows_to_bundle(baseline_rows) if baseline_rows else None
        )
        expanded_bundle = (
            _rows_to_bundle(expanded_rows) if expanded_rows else None
        )
        status, decision = gate_entry_decision(
            triggered_query_ids=triggered_ids,
            baseline=baseline_bundle,
            expanded=expanded_bundle,
            evaluated_on=evaluated_on,
        )
        proposals[entry.concept_id] = status
        decisions[entry.concept_id] = decision
        entry_reports[entry.concept_id] = {
            "law": entry.law,
            "canonical_ar": entry.canonical_ar,
            "status_before": entry.status,
            "proposed_status": status,
            "decision": decision,
            "triggered_rows": trigger_details,
        }
        base_hit = (
            f"{baseline_bundle['hit_at_5']}/{baseline_bundle['queries']}"
            if baseline_bundle
            else "0/0"
        )
        exp_hit = (
            f"{expanded_bundle['hit_at_5']}/{expanded_bundle['queries']}"
            if expanded_bundle
            else "0/0"
        )
        base_mrr = baseline_bundle["mrr"] if baseline_bundle else 0.0
        exp_mrr = expanded_bundle["mrr"] if expanded_bundle else 0.0
        print(
            f"  [{index:02d}/{len(registry.entries)}] {entry.concept_id}: "
            f"{status} hit@5={base_hit}->{exp_hit} "
            f"MRR={base_mrr:.4f}->{exp_mrr:.4f}",
            flush=True,
        )

    updated_registry = _with_proposed_statuses(
        registry, proposals, decisions
    )
    vocabulary_report = _combined_config(
        vocabulary, updated_registry, evaluator
    )
    natural_report = _combined_config(
        natural, updated_registry, evaluator
    )
    guard = {
        "vocabulary_hit_at_5_regressions": vocabulary_report[
            "hit_at_5_regressions"
        ],
        "natural_hit_at_5_regressions": natural_report[
            "hit_at_5_regressions"
        ],
    }
    guard["passed"] = not (
        guard["vocabulary_hit_at_5_regressions"]
        or guard["natural_hit_at_5_regressions"]
    )
    summary = {
        "entries": len(registry.entries),
        "approved": sum(status == "approved" for status in proposals.values()),
        "candidate": sum(
            status == "candidate" for status in proposals.values()
        ),
        "rejected": sum(status == "rejected" for status in proposals.values()),
    }
    return {
        "registry_version": registry.registry_version,
        "evaluated_on": evaluated_on or date.today().isoformat(),
        "settings": {
            "collection": retriever.settings.qdrant_collection,
            "dense_model": retriever.settings.hf_embedding_model,
            "dense_dimension": retriever.settings.hf_embedding_dim,
            "prefetch_limit": retriever.settings.retrieval_prefetch_limit,
            "retrieval_top_k": retriever.settings.retrieval_top_k,
            "rerank_top_k": retriever.settings.rerank_top_k,
            "flashrank_model": retriever.settings.flashrank_model,
            "context_max_chunks": retriever.settings.rag_context_max_chunks,
            "llm_calls": 0,
        },
        "dataset": {
            "vocabulary_queries": len(vocabulary),
            "natural_queries": len(natural),
        },
        "summary": summary,
        "proposed_statuses": proposals,
        "entry_results": entry_reports,
        "combined": {
            "registry_entries_used": sorted(
                concept_id
                for concept_id, status in proposals.items()
                if status == "approved"
            ),
            "vocabulary": vocabulary_report,
            "natural": natural_report,
        },
        "guard": guard,
    }


def apply_decisions_to_registry(
    path: Path, report: dict[str, Any]
) -> None:
    """Write evaluated statuses and decisions back to the registry JSON."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    results = report["entry_results"]
    for entry in payload.get("entries", []):
        result = results.get(entry.get("concept_id"))
        if result is None:
            continue
        entry["status"] = result["proposed_status"]
        entry["decision"] = result["decision"]
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python tools/evaluate_concept_registry.py",
        description=(
            "Evaluate the Stage 1 concept registry locally (no Groq calls)."
        ),
    )
    parser.add_argument(
        "--registry", type=Path, default=DEFAULT_REGISTRY
    )
    parser.add_argument(
        "--vocabulary", type=Path, default=DEFAULT_VOCABULARY
    )
    parser.add_argument("--natural", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument(
        "--apply-decisions",
        action="store_true",
        help="Write evaluated statuses/decisions back to the registry JSON.",
    )
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    registry = load_concept_registry(args.registry)
    vocabulary = load_queries(args.vocabulary)
    natural = load_queries(args.natural)
    retriever = HybridRetriever(get_settings())

    print(
        f"Evaluating {len(registry.entries)} concepts on "
        f"{len(vocabulary)} vocabulary rows and {len(natural)} natural rows...",
        flush=True,
    )
    report = evaluate_registry(
        retriever, vocabulary, natural, registry
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = report["summary"]
    print("=" * 92)
    print(
        "Entry decisions: "
        f"approved={summary['approved']} candidate={summary['candidate']} "
        f"rejected={summary['rejected']}"
    )
    for label in ("vocabulary", "natural"):
        combined = report["combined"][label]
        base = combined["baseline"]
        exp = combined["expanded"]
        print(
            f"Combined approved-only {label}: "
            f"hit@5={base['hit_at_5']}/{base['queries']} -> "
            f"{exp['hit_at_5']}/{exp['queries']} "
            f"MRR={base['mrr']} -> {exp['mrr']} "
            f"nDCG@5={base['ndcg_at_5']} -> {exp['ndcg_at_5']} "
            f"regressions={combined['hit_at_5_regressions']}"
        )
    print(f"Guard passed: {report['guard']['passed']}")
    print(f"wrote {args.json_out}")

    if args.apply_decisions:
        if not report["guard"]["passed"]:
            print(
                "Refusing to apply decisions: combined approved-only config "
                "has a Hit@5 regression."
            )
            return 1
        apply_decisions_to_registry(args.registry, report)
        print(f"applied decisions to {args.registry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
