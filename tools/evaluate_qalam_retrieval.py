"""Run the labeled retrieval queries through the production hybrid retriever.

This is a functional integration check for the Qalam collection. It uses the
same ``HybridRetriever`` as the application: E5 dense + Arabic BM25 + RRF +
FlashRank. It never writes to Qdrant and never re-embeds the corpus.

Usage:
    python tools/evaluate_qalam_retrieval.py
    python tools/evaluate_qalam_retrieval.py --json-out phase3_results.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.arabic_text import normalize_arabic, normalize_article_key
from src.config import get_settings
from src.rag.retriever import HybridRetriever, RetrievedChunk

DEFAULT_QUERIES = PROJECT_ROOT / "evaluation" / "retrieval_queries.jsonl"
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


def normalize_document_identifier(value: Any) -> str:
    """Normalize a filename, stem, or labeled document id for comparison."""
    if value is None:
        return ""
    text = normalize_arabic(str(value)).casefold().strip().replace("\\", "/")
    name = text.rsplit("/", 1)[-1]
    if name.endswith(".pdf"):
        name = name[:-4]
    return _SPACES.sub(" ", _PUNCTUATION.sub(" ", name)).strip()


def normalize_scope(value: Any) -> str:
    text = str(value or "main").strip().casefold()
    return _SCOPE_ALIASES.get(text, text)


def load_queries(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"No queries found in {path}")
    return rows


def matches_expected(
    chunk: RetrievedChunk,
    expected: dict[str, Any],
) -> bool:
    if normalize_document_identifier(expected.get("document_id")) != (
        normalize_document_identifier(chunk.source_file)
    ):
        return False
    if normalize_article_key(expected.get("article_number")) != (
        normalize_article_key(chunk.article_number)
    ):
        return False
    return normalize_scope(expected.get("provision_scope")) == normalize_scope(
        chunk.provision_scope
    )


def _snippet(text: str, limit: int = 170) -> str:
    return _SPACES.sub(" ", text).strip()[:limit]


def evaluate(
    retriever: HybridRetriever,
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    reciprocal_rank = 0.0
    hit_counts = {1: 0, 3: 0, 5: 0}

    for row in queries:
        chunks = retriever.retrieve(row["query"])
        expected = row.get("expected_sources") or []
        matched_rank: int | None = None
        results: list[dict[str, Any]] = []
        for rank, chunk in enumerate(chunks, start=1):
            matched = any(matches_expected(chunk, item) for item in expected)
            if matched and matched_rank is None:
                matched_rank = rank
            results.append(
                {
                    "rank": rank,
                    "matched": matched,
                    "article_number": chunk.article_number,
                    "citation_label": chunk.citation_label,
                    "law_name_ar": chunk.law_name_ar,
                    "source_file": chunk.source_file,
                    "provision_scope": chunk.provision_scope,
                    "pages": list(chunk.pages),
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "retrieval_score": round(chunk.retrieval_score, 4),
                    "rerank_score": (
                        round(chunk.rerank_score, 4)
                        if chunk.rerank_score is not None
                        else None
                    ),
                    "snippet": _snippet(chunk.text),
                }
            )
        if matched_rank is not None:
            reciprocal_rank += 1.0 / matched_rank
            for cutoff in hit_counts:
                if matched_rank <= cutoff:
                    hit_counts[cutoff] += 1
        rows.append(
            {
                "query_id": row["query_id"],
                "query": row["query"],
                "notes": row.get("notes", ""),
                "expected_sources": expected,
                "matched_rank": matched_rank,
                "results": results,
            }
        )

    total = len(queries)
    return {
        "settings": {
            "collection": retriever.settings.qdrant_collection,
            "dense_model": retriever.settings.hf_embedding_model,
            "dense_dimension": retriever.settings.hf_embedding_dim,
            "prefetch_limit": retriever.settings.retrieval_prefetch_limit,
            "retrieval_top_k": retriever.settings.retrieval_top_k,
            "rerank_top_k": retriever.settings.rerank_top_k,
            "flashrank_model": retriever.settings.flashrank_model,
        },
        "metrics": {
            "queries": total,
            "hit_at_1": hit_counts[1],
            "hit_at_3": hit_counts[3],
            "hit_at_5": hit_counts[5],
            "mrr": round(reciprocal_rank / total, 4) if total else 0.0,
        },
        "queries": rows,
    }


def _print_report(report: dict[str, Any]) -> None:
    settings = report["settings"]
    print(
        "settings:",
        f"collection={settings['collection']}",
        f"dense={settings['dense_model']}@{settings['dense_dimension']}",
        f"prefetch={settings['prefetch_limit']}",
        f"top_k={settings['retrieval_top_k']}",
        f"rerank_top_k={settings['rerank_top_k']}",
        f"reranker={settings['flashrank_model']}",
    )
    for row in report["queries"]:
        rank = row["matched_rank"]
        outcome = f"hit@{rank}" if rank else "MISS"
        print("\n" + "=" * 100)
        print(f"{row['query_id']} {outcome} | {row['query']}")
        print(f"expected: {row['expected_sources']}")
        for result in row["results"]:
            marker = " *MATCH*" if result["matched"] else ""
            print(
                f"  #{result['rank']} {result['citation_label']} | "
                f"{result['source_file']} | scope={result['provision_scope']} | "
                f"pages={result['pages']} | rrf={result['retrieval_score']} | "
                f"rerank={result['rerank_score']}{marker}"
            )
            print(f"      {result['snippet']}")
    metrics = report["metrics"]
    print("\n" + "=" * 100)
    print(
        "summary:",
        f"hit@1={metrics['hit_at_1']}/{metrics['queries']}",
        f"hit@3={metrics['hit_at_3']}/{metrics['queries']}",
        f"hit@5={metrics['hit_at_5']}/{metrics['queries']}",
        f"MRR={metrics['mrr']}",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python tools/evaluate_qalam_retrieval.py",
        description=(
            "Run evaluation/retrieval_queries.jsonl through the production "
            "hybrid retriever."
        ),
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=DEFAULT_QUERIES,
        help="Labeled query JSONL file.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write the full per-query report as JSON.",
    )
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    queries = load_queries(args.queries)
    report = evaluate(HybridRetriever(get_settings()), queries)
    _print_report(report)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
