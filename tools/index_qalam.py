"""Embed and index the final Qalam-only corpus, then verify hybrid retrieval."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.ingestion.qalam_indexer import (
    INGESTION_MANIFEST_NAME,
    OLD_AZURE_COLLECTION,
    IndexingError,
    build_ingestion_manifest,
    index_qalam_chunks,
    load_final_chunks,
)
from src.rag.retriever import HybridRetriever
from src.vectorstore import create_qdrant_client

logger = logging.getLogger("qalam_index")

SMOKE_QUERIES: tuple[tuple[str, str], ...] = (
    ("مدونة التجارة", "ما هي مدة التقادم في مدونة التجارة؟"),
    ("مدونة الشغل", "ما هي حقوق العامل عند إنهاء عقد الشغل؟"),
    (
        "القانون رقم 09.08 المتعلق بحماية الأشخاص الذاتيين "
        "تجاه معالجة المعطيات ذات الطابع الشخصي",
        "ما هي شروط معالجة المعطيات ذات الطابع الشخصي؟",
    ),
    (
        "القانون رقم 103.12 المتعلق بمؤسسات الائتمان "
        "والهيئات المعتبرة في حكمها",
        "ما هي شروط الحصول على اعتماد مؤسسة ائتمان؟",
    ),
    (
        "القانون رقم 55.19 المتعلق بتبسيط المساطر والإجراءات الإدارية",
        "ما هي مدة صلاحية الوثائق الإدارية؟",
    ),
)


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _old_collection_state(client, collection: str) -> dict[str, object]:
    exists = client.collection_exists(collection)
    points = client.get_collection(collection).points_count if exists else None
    return {"name": collection, "present_before": exists, "points_before": points}


def _verify_old_collection(
    client,
    before: dict[str, object],
) -> dict[str, object]:
    name = str(before["name"])
    exists = client.collection_exists(name)
    points = client.get_collection(name).points_count if exists else None
    unchanged = (
        exists == before["present_before"] and points == before["points_before"]
    )
    if not unchanged:
        raise IndexingError(
            f"Old collection '{name}' changed during indexing "
            f"(before={before['present_before']}/{before['points_before']}, "
            f"after={exists}/{points})."
        )
    return {
        **before,
        "present_after": exists,
        "points_after": points,
        "unchanged": unchanged,
    }


def _run_smoke_queries(settings) -> list[dict[str, object]]:
    retriever = HybridRetriever(settings)
    checks: list[dict[str, object]] = []
    for law_name, query in SMOKE_QUERIES:
        results = retriever.retrieve(query, law_name=law_name)
        if not results:
            raise IndexingError(
                f"Hybrid retrieval returned no results for query {query!r} "
                f"filtered to {law_name!r}."
            )
        wrong_law = [
            result.law_name_ar for result in results if result.law_name_ar != law_name
        ]
        if wrong_law:
            raise IndexingError(
                f"Hybrid retrieval filter leaked another law for {law_name!r}: "
                f"{wrong_law}"
            )
        checks.append(
            {
                "query": query,
                "law_name": law_name,
                "result_count": len(results),
                "top_results": [
                    {
                        "source_file": result.source_file,
                        "article_number": result.article_number,
                        "pages": list(result.pages),
                        "retrieval_score": round(result.retrieval_score, 6),
                        "rerank_score": (
                            round(result.rerank_score, 6)
                            if result.rerank_score is not None
                            else None
                        ),
                    }
                    for result in results[:3]
                ],
            }
        )
        logger.info(
            "Smoke query OK: %s result(s) for %s", len(results), law_name
        )
    return checks


def main() -> int:
    _configure_stdout()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Embed and index all final Qalam chunks into Qdrant."
    )
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=settings.data_dir / "qalam_final_chunks",
        help="Directory containing manifest.json and *.chunks.json.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=settings.index_batch_size,
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and rebuild only the target moroccan_law_qalam_* collection.",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip hybrid retrieval smoke queries (not recommended).",
    )
    args = parser.parse_args()

    chunks_dir = args.chunks_dir.resolve()
    chunks, _ = load_final_chunks(chunks_dir)
    logger.info(
        "Target collection '%s' with %s final Qalam chunks",
        settings.qdrant_collection,
        len(chunks),
    )

    client = create_qdrant_client(settings)
    old_state = _old_collection_state(client, OLD_AZURE_COLLECTION)
    result = index_qalam_chunks(
        settings,
        chunks_dir,
        client=client,
        recreate=args.recreate,
        batch_size=args.batch_size,
        retries=args.retries,
    )
    preserved = _verify_old_collection(client, old_state)

    smoke_queries = [] if args.skip_smoke else _run_smoke_queries(settings)
    manifest = build_ingestion_manifest(
        chunks_dir=chunks_dir,
        settings=settings,
        result=result,
        smoke_queries=smoke_queries,
        preserved_collection=preserved,
    )
    manifest_path = chunks_dir / INGESTION_MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "collection": result.collection,
        "total_chunks": result.total_chunks,
        "embedded": result.embedded,
        "indexed": result.indexed,
        "embedding_model": result.model,
        "model_revision": result.model_revision,
        "dimension": result.dimension,
        "point_ids_verified": result.point_ids_verified,
        "payload_text_verified": result.payload_text_verified,
        "dense_dimensions_verified": result.dense_dimensions_verified,
        "smoke_queries": len(smoke_queries),
        "old_collection_unchanged": preserved["unchanged"],
        "manifest": str(manifest_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
