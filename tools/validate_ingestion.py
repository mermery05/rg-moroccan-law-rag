"""Validate chunk JSONL files and the matching Qdrant payloads.

Usage: python tools/validate_ingestion.py [--source-file NAME]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qdrant_client import models

from src.config import get_settings
from src.vectorstore import create_qdrant_client


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _load_records(chunks_dir: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for path in sorted(chunks_dir.glob("*.jsonl")):
        records = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        if records:
            grouped[records[0]["source_file"]] = records
    return grouped


def _scroll_points(client, collection: str) -> list[models.Record]:
    points: list[models.Record] = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch)
        if offset is None:
            break
    return points


def _chunk_report(source_file: str, records: list[dict]) -> dict:
    ids = [record["id"] for record in records]
    keys = Counter(
        (
            record["article_number"],
            record.get("chapter") or "",
            record.get("chunk_part", 1),
        )
        for record in records
    )
    pages = [
        page
        for record in records
        for page in (record.get("pages") or [])
    ]
    missing_pages = sum(1 for record in records if not record.get("pages"))
    return {
        "source_file": source_file,
        "law_name_ar": records[0].get("law_name_ar"),
        "chunks": len(records),
        "unique_ids": len(set(ids)),
        "articles": len({record["article_number"] for record in records}),
        "duplicate_keys": sum(1 for count in keys.values() if count > 1),
        "empty_text": sum(1 for record in records if not record.get("text", "").strip()),
        "missing_pages": missing_pages,
        "page_min": min(pages) if pages else None,
        "page_max": max(pages) if pages else None,
        "chunk_parts": sum(1 for record in records if record.get("chunk_total", 1) > 1),
    }


def main() -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-file", help="Only validate this source file name.")
    args = parser.parse_args()

    settings = get_settings()
    grouped = _load_records(settings.chunks_dir)
    if args.source_file:
        grouped = {
            name: records
            for name, records in grouped.items()
            if name == args.source_file
        }

    client = create_qdrant_client(settings)
    points = _scroll_points(client, settings.qdrant_collection)
    by_source: dict[str, list[models.Record]] = defaultdict(list)
    for point in points:
        payload = point.payload or {}
        by_source[str(payload.get("source_file") or "")].append(point)

    print(f"collection={settings.qdrant_collection} total_points={len(points)}")
    for source_file, records in grouped.items():
        report = _chunk_report(source_file, records)
        qdrant_points = by_source.get(source_file, [])
        qdrant_ids = {str(point.id) for point in qdrant_points}
        local_ids = {record["id"] for record in records}
        qdrant_missing_pages = sum(
            1 for point in qdrant_points if not (point.payload or {}).get("pages")
        )
        report.update(
            {
                "qdrant_points": len(qdrant_points),
                "qdrant_missing_pages": qdrant_missing_pages,
                "qdrant_ids_match": qdrant_ids == local_ids,
            }
        )
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))

    print("points_by_source:")
    for source_file, source_points in sorted(by_source.items()):
        print(f"  {source_file}: {len(source_points)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
