"""Build the deterministic Graph-lite concept graph (no LLM calls).

Edges come only from explicit article cross-references inside the source
articles of evaluated registry concepts. Only references that resolve to an
existing article in the same corpus law are stored. A reference also records
``target_concept_id`` when that target article is a concept's source article.

Usage:
    python tools/build_concept_graph.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.arabic_text import normalize_arabic, normalize_article_key
from src.rag.concepts import ConceptRegistry, load_concept_registry

DEFAULT_REGISTRY = PROJECT_ROOT / "src" / "rag" / "concept_registry.v1.json"
DEFAULT_CHUNKS_DIR = PROJECT_ROOT / "data" / "qalam_final_chunks"
DEFAULT_GRAPH_OUT = PROJECT_ROOT / "src" / "rag" / "concept_graph.v1.json"

# Explicit statutory cross-references such as "المادة 4", "المادتين 67 و128",
# "المواد 596 و597 و599" and "المواد من 601 إلى 605".
_REFERENCE_PATTERN = re.compile(
    r"(?:المادة|المادتين|المواد)\s+(?:رقم\s+)?(?:من\s+)?"
    r"([0-9٠-٩]+(?:\s*(?:و|,|،|إلى|الى)\s*[0-9٠-٩]+)*)"
)
_RANGE_SPLIT = re.compile(r"\s+(?:إلى|الى|الي)\s+")
_LIST_SPLIT = re.compile(r"\s*[و,،]\s*")
_MAX_RANGE_SIZE = 50


def extract_article_references(text: str) -> list[tuple[str, str]]:
    """Return ``(normalized_target_article, evidence_phrase)`` pairs in order."""

    references: list[tuple[str, str]] = []
    for match in _REFERENCE_PATTERN.finditer(text or ""):
        phrase = match.group(0).strip()
        captured = normalize_arabic(match.group(1))
        for part in _LIST_SPLIT.split(captured):
            part = part.strip()
            if not part:
                continue
            bounds = _RANGE_SPLIT.split(part)
            if (
                len(bounds) == 2
                and bounds[0].isdigit()
                and bounds[1].isdigit()
            ):
                start, end = int(bounds[0]), int(bounds[1])
                if 0 <= end - start <= _MAX_RANGE_SIZE:
                    targets = [str(value) for value in range(start, end + 1)]
                else:
                    targets = []
            else:
                targets = [str(int(value)) for value in re.findall(r"\d+", part)]
            for target in targets:
                key = normalize_article_key(target)
                if key:
                    references.append((key, phrase))
    return references


def _chunk_order(chunk: Mapping[str, Any]) -> tuple[int, int, str]:
    return (
        int(chunk.get("chunk_part") or 0),
        int(chunk.get("source_start") or 0),
        str(chunk.get("chunk_id") or ""),
    )


def load_corpus_chunks(chunks_dir: Path) -> dict[str, dict[str, Any]]:
    chunks: dict[str, dict[str, Any]] = {}
    for path in sorted(chunks_dir.glob("*.chunks.json")):
        for chunk in json.loads(path.read_text(encoding="utf-8")):
            chunk_id = str(chunk.get("chunk_id") or "")
            if chunk_id:
                chunks[chunk_id] = chunk
    return chunks


def build_concept_graph(
    registry: ConceptRegistry,
    chunks: Mapping[str, Mapping[str, Any]],
    *,
    created: str | None = None,
) -> dict[str, Any]:
    """Build the serializable graph payload from registry and corpus chunks."""

    document_by_law: dict[str, str] = {}
    for entry in registry.entries:
        for evidence in entry.evidence:
            chunk = chunks.get(evidence.chunk_id)
            if chunk is None:
                raise ValueError(
                    f"Evidence chunk {evidence.chunk_id!r} for "
                    f"{entry.concept_id!r} is absent from the corpus."
                )
            source_file = str(chunk.get("source_file") or "")
            if not source_file:
                raise ValueError(
                    f"Evidence chunk {evidence.chunk_id!r} has no source_file."
                )
            previous = document_by_law.setdefault(entry.law, source_file)
            if previous != source_file:
                raise ValueError(
                    f"Law {entry.law!r} maps to multiple source files: "
                    f"{previous!r} and {source_file!r}."
                )

    article_chunks: dict[str, dict[str, list[Mapping[str, Any]]]] = {
        law: {} for law in document_by_law
    }
    for chunk in chunks.values():
        source_file = str(chunk.get("source_file") or "")
        for law, document in document_by_law.items():
            if source_file != document:
                continue
            article = normalize_article_key(chunk.get("article_number"))
            if article:
                article_chunks[law].setdefault(article, []).append(chunk)

    concept_by_article: dict[tuple[str, str], str] = {}
    for entry in registry.entries:
        for article in entry.source_articles:
            key = normalize_article_key(article)
            if not key:
                raise ValueError(
                    f"Concept {entry.concept_id!r} has an invalid source "
                    f"article {article!r}."
                )
            existing = concept_by_article.setdefault((entry.law, key), entry.concept_id)
            if existing != entry.concept_id:
                raise ValueError(
                    f"Article {entry.law}:{key} is shared by {existing!r} "
                    f"and {entry.concept_id!r}."
                )

    nodes = [
        {
            "concept_id": entry.concept_id,
            "law": entry.law,
            "source_articles": list(entry.source_articles),
        }
        for entry in registry.entries
    ]
    edges: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for entry in registry.entries:
        law_articles = article_chunks.get(entry.law, {})
        for source_article in entry.source_articles:
            source_key = normalize_article_key(source_article)
            if not source_key:
                continue
            source_chunks = sorted(
                law_articles.get(source_key, []), key=_chunk_order
            )
            for chunk in source_chunks:
                for target_key, phrase in extract_article_references(
                    str(chunk.get("text") or "")
                ):
                    if target_key == source_key:
                        continue
                    if target_key not in law_articles:
                        continue
                    dedupe_key = (
                        entry.concept_id,
                        entry.law,
                        source_key,
                        target_key,
                    )
                    if dedupe_key in seen:
                        continue
                    seen.add(dedupe_key)
                    edges.append(
                        {
                            "source_concept_id": entry.concept_id,
                            "target_concept_id": concept_by_article.get(
                                (entry.law, target_key)
                            ),
                            "law": entry.law,
                            "source_article": source_key,
                            "target_article": target_key,
                            "relation": "explicit_article_reference",
                            "evidence": {
                                "chunk_id": str(chunk.get("chunk_id") or ""),
                                "phrase": phrase,
                            },
                        }
                    )

    return {
        "schema_version": 1,
        "graph_version": "concept_graph.v1",
        "created": created or date.today().isoformat(),
        "source_registry_version": registry.registry_version,
        "nodes": nodes,
        "edges": edges,
        "summary": {
            "concepts": len(nodes),
            "provision_references": len(edges),
            "concept_edges": sum(
                edge["target_concept_id"] is not None for edge in edges
            ),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python tools/build_concept_graph.py",
        description="Build the Graph-lite concept graph from corpus evidence.",
    )
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_GRAPH_OUT)
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    registry = load_concept_registry(args.registry)
    chunks = load_corpus_chunks(args.chunks_dir)
    payload = build_concept_graph(registry, chunks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = payload["summary"]
    print(
        f"Built {payload['graph_version']}: {summary['concepts']} concepts, "
        f"{summary['provision_references']} provision references, "
        f"{summary['concept_edges']} concept-to-concept edges -> {args.out}"
    )
    for edge in payload["edges"]:
        if edge["target_concept_id"] is not None:
            print(
                f"  {edge['source_concept_id']} "
                f"(art. {edge['source_article']}) -> "
                f"{edge['target_concept_id']} (art. {edge['target_article']}) "
                f"[{edge['evidence']['phrase']}]"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
