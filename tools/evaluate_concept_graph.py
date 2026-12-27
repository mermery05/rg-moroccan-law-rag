"""Evaluate Graph-lite concept traversal locally (no Groq calls).

Baseline is approved-only concept expansion; expanded is approved-only concept
expansion plus one-hop graph neighbor terms. Both vocabulary and natural
datasets are evaluated, and a simple guard checks that graph traversal does
not regress Hit@5 or aggregate MRR. The runtime switch remains default-off.

Usage:
    python tools/evaluate_concept_graph.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.arabic_text import normalize_arabic
from src.config import get_settings
from src.rag.concept_graph import (
    ConceptGraph,
    concept_graph_terms,
    load_concept_graph,
    traverse_concept_graph,
)
from src.rag.concepts import (
    ConceptRegistry,
    concept_canonical_terms,
    load_concept_registry,
    match_concepts,
)
from src.rag.retriever import HybridRetriever
from tools.evaluate_concept_registry import (
    DEFAULT_VOCABULARY,
    _LocalEvaluator,
    _aggregate,
    _append_terms,
    _deltas,
    _groups_to_bundle,
    _metric_bundle,
    _rows_to_bundle,
)
from tools.evaluate_retrieval_mvp import DEFAULT_QUERIES, load_queries

DEFAULT_GRAPH = PROJECT_ROOT / "src" / "rag" / "concept_graph.v1.json"
DEFAULT_JSON_OUT = PROJECT_ROOT / "evaluation" / "concept_graph_evaluation.json"


def runtime_expansion(
    row: dict[str, Any],
    registry: ConceptRegistry,
    graph: ConceptGraph,
) -> dict[str, Any]:
    """Mirror runtime matching and traversal for offline graph evaluation."""

    matches = []
    concept_ids: list[str] = []
    for text in (row["query"], row["query_ar"]):
        for match in match_concepts(text, registry, laws=[row["law"]]):
            matches.append(match)
            if match.concept_id not in concept_ids:
                concept_ids.append(match.concept_id)
    direct_terms = concept_canonical_terms(matches)
    concept_query, concept_added = _append_terms(row["query_ar"], direct_terms)
    hops = traverse_concept_graph(matches, registry=registry, graph=graph)
    neighbor_terms = concept_graph_terms(hops)
    graph_added: list[str] = []
    normalized = normalize_arabic(concept_query)
    for term in neighbor_terms:
        normalized_term = normalize_arabic(term)
        if (
            normalized_term
            and normalized_term not in normalized
            and term not in graph_added
        ):
            graph_added.append(term)
    graph_query = (
        f"{concept_query} {' '.join(graph_added)}"
        if graph_added
        else concept_query
    )
    return {
        "concept_ids": concept_ids,
        "direct_terms": direct_terms,
        "neighbor_terms": neighbor_terms,
        "concept_query_ar": concept_query,
        "concept_added_terms": concept_added,
        "graph_query_ar": graph_query,
        "graph_added_terms": graph_added,
        "graph_hops": [hop.summary() for hop in hops],
    }


def evaluate_dataset(
    rows: list[dict[str, Any]],
    registry: ConceptRegistry,
    graph: ConceptGraph,
    evaluator: _LocalEvaluator,
) -> dict[str, Any]:
    raw_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    expanded_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    for row in rows:
        expansion = runtime_expansion(row, registry, graph)
        raw_metrics = evaluator.metrics(row, row["query_ar"])
        baseline_metrics = evaluator.metrics(row, expansion["concept_query_ar"])
        expanded_metrics = evaluator.metrics(row, expansion["graph_query_ar"])
        context = {
            "query_id": row["query_id"],
            "language": row["language"],
            "query_type": row["query_type"],
            "perspective": row["perspective"],
            "law": row["law"],
        }
        raw_rows.append({**context, **raw_metrics})
        baseline_rows.append({**context, **baseline_metrics})
        expanded_rows.append({**context, **expanded_metrics})
        raw_bundle = _metric_bundle(_aggregate([{**context, **raw_metrics}]))
        baseline_bundle = _metric_bundle(
            _aggregate([{**context, **baseline_metrics}])
        )
        expanded_bundle = _metric_bundle(
            _aggregate([{**context, **expanded_metrics}])
        )
        query_rows.append(
            {
                "query_id": row["query_id"],
                "law": row["law"],
                "language": row["language"],
                "query_ar": row["query_ar"],
                "concept_ids": expansion["concept_ids"],
                "concept_query_ar": expansion["concept_query_ar"],
                "concept_added_terms": expansion["concept_added_terms"],
                "graph_added_terms": expansion["graph_added_terms"],
                "graph_hops": expansion["graph_hops"],
                "raw": raw_bundle,
                "baseline": baseline_bundle,
                "expanded": expanded_bundle,
                "deltas": _deltas(baseline_bundle, expanded_bundle),
            }
        )
    raw_bundle = _rows_to_bundle(raw_rows)
    baseline_bundle = _rows_to_bundle(baseline_rows)
    expanded_bundle = _rows_to_bundle(expanded_rows)
    return {
        "raw": raw_bundle,
        "baseline": baseline_bundle,
        "expanded": expanded_bundle,
        "deltas": _deltas(baseline_bundle, expanded_bundle),
        "raw_to_graph_deltas": _deltas(raw_bundle, expanded_bundle),
        "hit_at_5_regressions": [
            item["query_id"]
            for item in query_rows
            if item["baseline"]["hit_at_5"]
            and not item["expanded"]["hit_at_5"]
        ],
        "mrr_regressions": [
            item["query_id"]
            for item in query_rows
            if item["expanded"]["mrr"] < item["baseline"]["mrr"]
        ],
        "groups": {
            "baseline": _groups_to_bundle(baseline_rows),
            "expanded": _groups_to_bundle(expanded_rows),
        },
        "queries": query_rows,
    }


def graph_gate(
    vocabulary: dict[str, Any],
    natural: dict[str, Any],
) -> dict[str, Any]:
    """Simple safe-to-enable gate; never changes the default-off runtime flag."""

    hit5_regressions = {
        "vocabulary": vocabulary["hit_at_5_regressions"],
        "natural": natural["hit_at_5_regressions"],
    }
    mrr_not_worse = (
        vocabulary["deltas"]["mrr"] >= 0.0
        and natural["deltas"]["mrr"] >= 0.0
    )
    passed = not any(hit5_regressions.values()) and mrr_not_worse
    improved = any(
        report["deltas"]["hit_at_5"] > 0 or report["deltas"]["mrr"] > 0.0
        for report in (vocabulary, natural)
    )
    return {
        "passed": passed,
        "improved": improved,
        "optional_flag_allowed": passed,
        "runtime_default": False,
        "hit_at_5_regressions": hit5_regressions,
        "mrr_deltas": {
            "vocabulary": vocabulary["deltas"]["mrr"],
            "natural": natural["deltas"]["mrr"],
        },
        "reason": (
            "No Hit@5 or aggregate MRR regression on either dataset; the "
            "graph flag remains default-off"
            + (
                " and is a measured improvement when explicitly enabled."
                if improved
                else "; graph traversal is neutral on these datasets."
            )
            if passed
            else "Graph traversal regressed Hit@5 or aggregate MRR; keep disabled."
        ),
    }


def evaluate_graph(
    retriever: HybridRetriever,
    vocabulary: list[dict[str, Any]],
    natural: list[dict[str, Any]],
    registry: ConceptRegistry,
    graph: ConceptGraph,
    *,
    evaluated_on: str | None = None,
) -> dict[str, Any]:
    evaluator = _LocalEvaluator(retriever)
    vocabulary_report = evaluate_dataset(
        vocabulary, registry, graph, evaluator
    )
    natural_report = evaluate_dataset(natural, registry, graph, evaluator)
    gate = graph_gate(vocabulary_report, natural_report)
    approved_ids = {
        entry.concept_id for entry in registry.entries if entry.approved
    }
    approved_edges = [
        edge
        for edge in graph.edges
        if edge.target_concept_id is not None
        and edge.source_concept_id in approved_ids
        and edge.target_concept_id in approved_ids
    ]
    return {
        "graph_version": graph.graph_version,
        "source_registry_version": graph.source_registry_version,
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
        "graph": {
            "nodes": len(graph.nodes),
            "provision_references": len(graph.edges),
            "concept_edges": sum(
                edge.target_concept_id is not None for edge in graph.edges
            ),
            "approved_concept_edges": [
                edge.summary() for edge in approved_edges
            ],
        },
        "dataset": {
            "vocabulary_queries": len(vocabulary),
            "natural_queries": len(natural),
        },
        "combined": {
            "vocabulary": vocabulary_report,
            "natural": natural_report,
        },
        "gate": gate,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python tools/evaluate_concept_graph.py",
        description="Evaluate Graph-lite traversal locally (no Groq calls).",
    )
    parser.add_argument("--registry", type=Path, default=Path(
        PROJECT_ROOT / "src" / "rag" / "concept_registry.v1.json"
    ))
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--vocabulary", type=Path, default=DEFAULT_VOCABULARY)
    parser.add_argument("--natural", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    registry = load_concept_registry(args.registry)
    graph = load_concept_graph(args.graph)
    vocabulary = load_queries(args.vocabulary)
    natural = load_queries(args.natural)
    retriever = HybridRetriever(get_settings())

    print(
        f"Evaluating {graph.graph_version} "
        f"({len(graph.nodes)} nodes, {len(graph.edges)} references) on "
        f"{len(vocabulary)} vocabulary and {len(natural)} natural rows...",
        flush=True,
    )
    report = evaluate_graph(
        retriever, vocabulary, natural, registry, graph
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("=" * 92)
    for label in ("vocabulary", "natural"):
        combined = report["combined"][label]
        base = combined["baseline"]
        expanded = combined["expanded"]
        print(
            f"Approved concepts -> +graph {label}: "
            f"hit@5={base['hit_at_5']}/{base['queries']} -> "
            f"{expanded['hit_at_5']}/{expanded['queries']} "
            f"MRR={base['mrr']} -> {expanded['mrr']} "
            f"nDCG@5={base['ndcg_at_5']} -> {expanded['ndcg_at_5']} "
            f"regressions={combined['hit_at_5_regressions']}"
        )
    gate = report["gate"]
    print(
        f"Gate passed: {gate['passed']} improved: {gate['improved']} "
        f"optional_flag_allowed: {gate['optional_flag_allowed']} "
        f"runtime_default: {gate['runtime_default']}"
    )
    print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
