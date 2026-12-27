"""Evaluate the retrieval MVP on the curated natural-language dataset.

Configurations (no Groq calls, curated Arabic queries):
  A: original curated query only
  B: original + one neutral reformulation (RRF)
  C: original + one perspective-aware reformulation (RRF)
  D: C plus the optional corpus-grounded terminology mapping

Metrics: Hit@1/3/5, MRR, nDCG@5, context precision, relevant provision
coverage, and multi-chunk completeness, grouped by language, query type,
perspective, and law. The original 20 direct-lookup queries are re-run as
controls without reformulation.

Usage:
    python tools/evaluate_retrieval_mvp.py
    python tools/evaluate_retrieval_mvp.py --json-out retrieval_mvp_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.arabic_text import normalize_arabic, normalize_article_key
from src.config import get_settings
from src.rag.retriever import HybridRetriever, RetrievedChunk, _rrf_merge
from src.rag.terminology import expand_query_terminology

DEFAULT_QUERIES = PROJECT_ROOT / "evaluation" / "retrieval_natural_queries.jsonl"
DEFAULT_CONTROLS = PROJECT_ROOT / "evaluation" / "retrieval_queries.jsonl"
DEFAULT_JSON_OUT = PROJECT_ROOT / "retrieval_mvp_results.json"

_PUNCTUATION = re.compile(r"[^\w\u0600-\u06ff]+", re.UNICODE)
_SPACES = re.compile(r"\s+")
_SCOPE_ALIASES = {
    "main": "main",
    "principal": "main",
    "original": "main",
    "amendment": "amendment",
    "amendement": "amendment",
    "modification": "amendment",
    "تعديل": "amendment",
}
_GROUP_FIELDS = ("language", "query_type", "perspective", "law")
_METRIC_FIELDS = (
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "mrr",
    "ndcg_at_5",
    "context_precision_at_5",
    "expanded_context_precision",
    "provision_coverage_at_5",
    "retrieval_multi_chunk_completeness",
    "multi_chunk_completeness",
)


def normalize_document_identifier(value: Any) -> str:
    if value is None:
        return ""
    text = normalize_arabic(str(value)).casefold().strip().replace("\\", "/")
    name = text.rsplit("/", 1)[-1]
    if name.endswith(".pdf"):
        name = name[:-4]
    return _SPACES.sub(" ", _PUNCTUATION.sub(" ", name)).strip()


def normalize_scope(value: Any) -> str:
    return _SCOPE_ALIASES.get(str(value or "main").strip().casefold(), "main")


def load_queries(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not rows:
        raise SystemExit(f"No queries found in {path}")
    return rows


def matches_expected(chunk: RetrievedChunk, expected: dict[str, Any]) -> bool:
    return (
        normalize_document_identifier(expected.get("document_id"))
        == normalize_document_identifier(chunk.source_file)
        and normalize_article_key(expected.get("article_number"))
        == normalize_article_key(chunk.article_number)
        and normalize_scope(expected.get("provision_scope"))
        == normalize_scope(chunk.provision_scope)
    )


def _snippet(text: str, limit: int = 180) -> str:
    return _SPACES.sub(" ", text).strip()[:limit]


def _result_summary(chunk: RetrievedChunk, rank: int, relevant: bool) -> dict[str, Any]:
    return {
        "rank": rank,
        "matched": relevant,
        "article_number": chunk.article_number,
        "citation_label": chunk.citation_label,
        "law_name_ar": chunk.law_name_ar,
        "source_file": chunk.source_file,
        "provision_scope": chunk.provision_scope,
        "chunk_id": chunk.chunk_id,
        "chunk_part": chunk.chunk_part,
        "chunk_total": chunk.chunk_total,
        "pages": list(chunk.pages),
        "retrieval_score": round(chunk.retrieval_score, 6),
        "rerank_score": (
            round(chunk.rerank_score, 6)
            if chunk.rerank_score is not None
            else None
        ),
        "snippet": _snippet(chunk.text),
    }


def _expected_chunk_total(
    expected: list[dict[str, Any]], chunks: list[RetrievedChunk]
) -> int:
    total = max(
        [int(item.get("chunk_total") or 1) for item in expected] + [1]
    )
    for chunk in chunks:
        if any(matches_expected(chunk, item) for item in expected):
            total = max(total, int(chunk.chunk_total or 1))
    return total


def _multi_chunk_parts(
    chunks: list[RetrievedChunk], expected: list[dict[str, Any]]
) -> set[int]:
    return {
        chunk.chunk_part
        for chunk in chunks
        if any(matches_expected(chunk, item) for item in expected)
    }


def query_metrics(
    seeds: list[RetrievedChunk],
    expanded: list[RetrievedChunk],
    expected: list[dict[str, Any]],
) -> dict[str, Any]:
    flags = [
        any(matches_expected(chunk, item) for item in expected)
        for chunk in seeds
    ]
    matched_rank = next(
        (rank for rank, flag in enumerate(flags, start=1) if flag), None
    )

    found_expected = {
        index
        for chunk in seeds[:5]
        for index, item in enumerate(expected)
        if matches_expected(chunk, item)
    }
    top5 = seeds[:5]
    context_precision_at_5 = (
        sum(flags[:5]) / len(top5) if top5 else 0.0
    )
    expanded_flags = [
        any(matches_expected(chunk, item) for item in expected)
        for chunk in expanded
    ]
    expanded_context_precision = (
        sum(expanded_flags) / len(expanded) if expanded else 0.0
    )

    gains = [1.0 if flag else 0.0 for flag in flags[:5]]
    dcg = sum(
        gain / math.log2(index + 2)
        for index, gain in enumerate(gains)
    )
    ideal_count = min(5, _expected_chunk_total(expected, seeds))
    idcg = sum(1.0 / math.log2(index + 2) for index in range(ideal_count))
    ndcg = dcg / idcg if idcg else 0.0

    total_chunks = _expected_chunk_total(expected, seeds)
    retrieval_parts = _multi_chunk_parts(seeds[:5], expected)
    expanded_parts = _multi_chunk_parts(expanded, expected)
    retrieval_completeness = (
        min(1.0, len(retrieval_parts) / total_chunks)
        if total_chunks > 1
        else None
    )
    expanded_completeness = (
        min(1.0, len(expanded_parts) / total_chunks)
        if total_chunks > 1
        else None
    )

    return {
        "matched_rank": matched_rank,
        "hit_at_1": bool(matched_rank and matched_rank <= 1),
        "hit_at_3": bool(matched_rank and matched_rank <= 3),
        "hit_at_5": bool(matched_rank and matched_rank <= 5),
        "mrr": (1.0 / matched_rank) if matched_rank else 0.0,
        "ndcg_at_5": round(ndcg, 6),
        "context_precision_at_5": round(context_precision_at_5, 6),
        "expanded_context_precision": round(expanded_context_precision, 6),
        "provision_coverage_at_5": round(
            len(found_expected) / len(expected), 6
        ),
        "retrieval_multi_chunk_completeness": retrieval_completeness,
        "multi_chunk_completeness": expanded_completeness,
    }


def _retrieve_candidates(
    retriever: HybridRetriever,
    query: str,
    cache: dict[str, list[RetrievedChunk]],
) -> list[RetrievedChunk]:
    """Return the pre-rerank hybrid candidates, cached per query text.

    Caching is essential for a fair ablation: Qdrant can order equally scored
    candidates differently between identical calls, so A/B/C must rerank the
    same primary candidate pool.
    """
    if query not in cache:
        candidates, _ = retriever._retrieve_candidates(query)
        cache[query] = candidates
    return cache[query]


def _expand_cached(
    retriever: HybridRetriever,
    seeds: list[RetrievedChunk],
    cache: dict[tuple[str, ...], list[RetrievedChunk]],
) -> list[RetrievedChunk]:
    key = tuple(chunk.chunk_id or chunk.text for chunk in seeds)
    if key not in cache:
        cache[key] = retriever.expand_provision_context(
            seeds,
            max_chunks=int(
                getattr(retriever.settings, "rag_context_max_chunks", 5)
            ),
        )
    return cache[key]


def _config_row(
    row: dict[str, Any],
    *,
    primary: str,
    alternative: str | None,
    terms: list[str],
    seeds: list[RetrievedChunk],
    expanded: list[RetrievedChunk],
) -> dict[str, Any]:
    expected = row.get("expected_sources") or []
    metrics = query_metrics(seeds, expanded, expected)
    return {
        "query_id": row["query_id"],
        "query": row["query"],
        "query_ar": primary,
        "alternative_query_ar": alternative,
        "terminology_terms": terms,
        "language": row["language"],
        "query_type": row["query_type"],
        "perspective": row["perspective"],
        "law": row["law"],
        "expected_sources": expected,
        **metrics,
        "results": [
            _result_summary(
                chunk,
                rank,
                any(matches_expected(chunk, item) for item in expected),
            )
            for rank, chunk in enumerate(seeds, start=1)
        ],
        "expanded_chunk_ids": [chunk.chunk_id for chunk in expanded],
        "expanded_articles": [
            {
                "article_number": chunk.article_number,
                "chunk_part": chunk.chunk_part,
                "chunk_total": chunk.chunk_total,
                "chunk_id": chunk.chunk_id,
                "matched": any(
                    matches_expected(chunk, item) for item in expected
                ),
            }
            for chunk in expanded
        ],
    }


def evaluate_configs(
    retriever: HybridRetriever,
    queries: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    rows: dict[str, list[dict[str, Any]]] = {
        "A_original": [],
        "B_original_plus_reformulation": [],
        "C_original_plus_perspective": [],
        "D_perspective_plus_terminology": [],
    }
    candidate_cache: dict[str, list[RetrievedChunk]] = {}
    expansion_cache: dict[tuple[str, ...], list[RetrievedChunk]] = {}

    for index, row in enumerate(queries, start=1):
        primary = row["query_ar"]
        neutral = row["alternative_query_ar"]
        perspective = row["perspective_query_ar"]
        primary_candidates = _retrieve_candidates(
            retriever, primary, candidate_cache
        )
        neutral_candidates = _retrieve_candidates(
            retriever, neutral, candidate_cache
        )
        perspective_candidates = _retrieve_candidates(
            retriever, perspective, candidate_cache
        )

        # D: terminology expansion applies to the primary retrieval query,
        # matching the production graph behavior.
        terms: list[str] = []
        for source_text in (row["query"], primary):
            _, matched = expand_query_terminology(source_text)
            for term in matched:
                if term not in terms:
                    terms.append(term)
        normalized_primary = normalize_arabic(primary)
        additions = [
            term
            for term in terms
            if normalize_arabic(term) not in normalized_primary
        ]
        d_primary = (
            f"{primary} {' '.join(additions)}" if additions else primary
        )
        if additions:
            d_candidates = _retrieve_candidates(
                retriever, d_primary, candidate_cache
            )
        else:
            d_candidates = primary_candidates

        config_seeds = {
            "A_original": retriever._rerank(primary, primary_candidates),
            "B_original_plus_reformulation": retriever._rerank(
                primary, _rrf_merge(primary_candidates, neutral_candidates)
            ),
            "C_original_plus_perspective": retriever._rerank(
                primary,
                _rrf_merge(primary_candidates, perspective_candidates),
            ),
            "D_perspective_plus_terminology": retriever._rerank(
                d_primary, _rrf_merge(d_candidates, perspective_candidates)
            ),
        }

        ranks: list[str] = []
        for name, seeds in config_seeds.items():
            expanded = _expand_cached(
                retriever, seeds, expansion_cache
            )
            candidate_row = _config_row(
                row,
                primary=d_primary if name.startswith("D_") else primary,
                alternative=(
                    None
                    if name.startswith("A_")
                    else (
                        neutral
                        if name.startswith("B_")
                        else perspective
                    )
                ),
                terms=terms if name.startswith("D_") else [],
                seeds=seeds,
                expanded=expanded,
            )
            rows[name].append(candidate_row)
            ranks.append(str(candidate_row["matched_rank"]))
        print(
            f"  {index}/{len(queries)} {row['query_id']} "
            f"A/B/C/D rank={','.join(ranks)}",
            flush=True,
        )

    return {
        name: {
            "metrics": _aggregate(config_rows),
            "groups": _groups(config_rows),
            "queries": config_rows,
        }
        for name, config_rows in rows.items()
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if not count:
        return {"queries": 0}

    def mean(key: str) -> float | None:
        values = [
            float(row[key]) for row in rows if row.get(key) is not None
        ]
        return round(sum(values) / len(values), 6) if values else None

    return {
        "queries": count,
        "hit_at_1": sum(bool(row["hit_at_1"]) for row in rows),
        "hit_at_3": sum(bool(row["hit_at_3"]) for row in rows),
        "hit_at_5": sum(bool(row["hit_at_5"]) for row in rows),
        "mrr": mean("mrr"),
        "ndcg_at_5": mean("ndcg_at_5"),
        "context_precision_at_5": mean("context_precision_at_5"),
        "expanded_context_precision": mean("expanded_context_precision"),
        "provision_coverage_at_5": mean("provision_coverage_at_5"),
        "retrieval_multi_chunk_completeness": mean(
            "retrieval_multi_chunk_completeness"
        ),
        "multi_chunk_completeness": mean("multi_chunk_completeness"),
        "multi_chunk_queries": sum(
            row.get("multi_chunk_completeness") is not None for row in rows
        ),
    }


def _groups(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        for field in _GROUP_FIELDS:
            grouped[field][str(row[field])].append(row)
    return {
        field: {
            value: _aggregate(group_rows)
            for value, group_rows in sorted(values.items())
        }
        for field, values in grouped.items()
    }


def evaluate_controls(
    retriever: HybridRetriever, controls: list[dict[str, Any]]
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for row in controls:
        expected = row.get("expected_sources") or []
        seeds = retriever.retrieve(row["query"])
        expanded = retriever.expand_provision_context(seeds)
        rows.append(
            {
                "query_id": row["query_id"],
                "query": row["query"],
                "expected_sources": expected,
                **query_metrics(seeds, expanded, expected),
            }
        )
    return {"metrics": _aggregate(rows), "queries": rows}


def _print_config(name: str, report: dict[str, Any]) -> None:
    metrics = report["metrics"]
    print(
        f"{name}: "
        f"hit@1={metrics['hit_at_1']}/{metrics['queries']} "
        f"hit@3={metrics['hit_at_3']}/{metrics['queries']} "
        f"hit@5={metrics['hit_at_5']}/{metrics['queries']} "
        f"MRR={metrics['mrr']} nDCG@5={metrics['ndcg_at_5']} "
        f"CP@5={metrics['context_precision_at_5']} "
        f"expanded_CP={metrics['expanded_context_precision']} "
        f"coverage@5={metrics['provision_coverage_at_5']} "
        f"multi-chunk={metrics['multi_chunk_completeness']}"
    )


def _print_groups(name: str, groups: dict[str, dict[str, Any]]) -> None:
    for field in _GROUP_FIELDS:
        print(f"  {field}:")
        for value, metrics in groups[field].items():
            print(
                f"    {value}: n={metrics['queries']} "
                f"hit@5={metrics['hit_at_5']}/{metrics['queries']} "
                f"MRR={metrics['mrr']} nDCG@5={metrics['ndcg_at_5']} "
                f"CP@5={metrics['context_precision_at_5']}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python tools/evaluate_retrieval_mvp.py",
        description=(
            "Evaluate A/B/C/D retrieval configurations on the curated "
            "natural-language dataset."
        ),
    )
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--controls", type=Path, default=DEFAULT_CONTROLS)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    queries = load_queries(args.queries)
    controls = load_queries(args.controls)
    retriever = HybridRetriever(get_settings())

    def build_report(
        configs: dict[str, Any], control_report: dict[str, Any] | None
    ) -> dict[str, Any]:
        return {
            "settings": {
                "collection": retriever.settings.qdrant_collection,
                "dense_model": retriever.settings.hf_embedding_model,
                "dense_dimension": retriever.settings.hf_embedding_dim,
                "prefetch_limit": retriever.settings.retrieval_prefetch_limit,
                "retrieval_top_k": retriever.settings.retrieval_top_k,
                "rerank_top_k": retriever.settings.rerank_top_k,
                "flashrank_model": retriever.settings.flashrank_model,
                "context_max_chunks": retriever.settings.rag_context_max_chunks,
                "multi_query": True,
                "alternative_rrf_weight": 0.5,
            },
            "dataset": {
                "natural_queries": len(queries),
                "controls": len(controls),
            },
            "configs": configs,
            "controls": control_report,
        }

    def write_report(
        configs: dict[str, Any], control_report: dict[str, Any] | None
    ) -> None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                build_report(configs, control_report),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  partial results written to {args.json_out}", flush=True)

    print("Evaluating controls (20 direct lookups, A only)...", flush=True)
    control_report = evaluate_controls(retriever, controls)
    write_report({}, control_report)

    print("Evaluating A/B/C/D with a shared primary candidate pool...", flush=True)
    configs = evaluate_configs(retriever, queries)
    write_report(configs, control_report)

    report = build_report(configs, control_report)

    for name, config in configs.items():
        print("=" * 100)
        _print_config(name, config)
        _print_groups(name, config["groups"])
    print("=" * 100)
    _print_config("controls (20 direct lookups, A only)", control_report)

    write_report(configs, control_report)
    print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
