"""Validation for the Graph-lite builder, loader, traversal, and evaluation gate."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.arabic_text import normalize_arabic, normalize_article_key
from src.config import Settings
from src.rag.concept_graph import (
    ConceptGraph,
    ConceptGraphEdge,
    clear_concept_graph_cache,
    concept_graph_terms,
    load_concept_graph,
    traverse_concept_graph,
)
from src.rag.concepts import (
    ConceptAlias,
    ConceptEntry,
    ConceptEvidence,
    ConceptMatch,
    ConceptRegistry,
    load_concept_registry,
)
from tools.build_concept_graph import (
    DEFAULT_CHUNKS_DIR,
    build_concept_graph,
    extract_article_references,
    load_corpus_chunks,
)
from tools.evaluate_concept_graph import graph_gate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = PROJECT_ROOT / "src" / "rag" / "concept_graph.v1.json"
REPORT_PATH = PROJECT_ROOT / "evaluation" / "concept_graph_evaluation.json"


def _chunks_by_id() -> dict[str, dict[str, Any]]:
    chunks: dict[str, dict[str, Any]] = {}
    for path in DEFAULT_CHUNKS_DIR.glob("*.chunks.json"):
        for chunk in json.loads(path.read_text(encoding="utf-8")):
            chunks[chunk["chunk_id"]] = chunk
    return chunks


def test_reference_extraction_handles_lists_and_ranges() -> None:
    references = extract_article_references(
        "المادة 594 والفقرتين الثالثة والرابعة من المادة 595، وكذا "
        "المواد 596 و597 و599 والمواد من 601 إلى 605."
    )
    assert [target for target, _ in references] == [
        "594",
        "595",
        "596",
        "597",
        "599",
        "601",
        "602",
        "603",
        "604",
        "605",
    ]
    assert references[0][1] == "المادة 594"
    assert references[-1][1] == "المواد من 601 إلى 605"


def test_graph_artifact_matches_registry_corpus_and_builder() -> None:
    registry = load_concept_registry()
    payload = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    chunks = _chunks_by_id()

    assert payload["schema_version"] == 1
    assert payload["graph_version"] == "concept_graph.v1"
    assert payload["source_registry_version"] == registry.registry_version
    assert payload["created"]
    assert [node["concept_id"] for node in payload["nodes"]] == [
        entry.concept_id for entry in registry.entries
    ]

    entries = registry.entries_by_id()
    node_ids = {node["concept_id"] for node in payload["nodes"]}
    edges = payload["edges"]
    assert edges
    assert payload["summary"] == {
        "concepts": len(payload["nodes"]),
        "provision_references": len(edges),
        "concept_edges": sum(
            edge["target_concept_id"] is not None for edge in edges
        ),
    }

    for edge in edges:
        source = entries[edge["source_concept_id"]]
        assert edge["source_concept_id"] in node_ids
        if edge["target_concept_id"] is not None:
            assert edge["target_concept_id"] in node_ids
        assert source.law == edge["law"]
        assert edge["source_article"] in source.source_articles
        assert edge["relation"] == "explicit_article_reference"
        evidence = edge["evidence"]
        chunk = chunks[evidence["chunk_id"]]
        assert normalize_article_key(chunk["article_number"]) == (
            normalize_article_key(edge["source_article"])
        )
        assert evidence["phrase"] in chunk["text"]
        if edge["target_concept_id"] is not None:
            target = entries[edge["target_concept_id"]]
            assert target.law == edge["law"]
            assert edge["target_article"] in target.source_articles
            assert edge["target_concept_id"] != edge["source_concept_id"]

    approved_edges = {
        (edge["source_concept_id"], edge["target_concept_id"])
        for edge in edges
        if edge["target_concept_id"] is not None
        and entries[edge["source_concept_id"]].approved
        and entries[edge["target_concept_id"]].approved
    }
    assert approved_edges == {
        ("admin_receipt", "admin_general_principles")
    }

    rebuilt = build_concept_graph(
        registry,
        load_corpus_chunks(DEFAULT_CHUNKS_DIR),
        created=payload["created"],
    )
    assert rebuilt == payload


def test_graph_loader_validates_and_clears_cache(tmp_path: Path) -> None:
    clear_concept_graph_cache()
    graph = load_concept_graph()
    assert graph.graph_version == "concept_graph.v1"
    assert graph.nodes
    assert any(edge.target_concept_id for edge in graph.edges)

    bad_path = tmp_path / "bad_graph.json"
    bad_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "graph_version": "bad",
                "created": "2026-12-27",
                "source_registry_version": "x",
                "nodes": [{"concept_id": "a"}],
                "edges": [
                    {
                        "source_concept_id": "a",
                        "target_concept_id": "missing",
                        "law": "law",
                        "source_article": "1",
                        "target_article": "2",
                        "relation": "explicit_article_reference",
                        "evidence": {"chunk_id": "c", "phrase": "المادة 2"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="target node"):
        load_concept_graph(bad_path)
    clear_concept_graph_cache()


def _entry(
    concept_id: str,
    canonical_ar: str,
    *,
    law: str = "law_a",
    status: str = "approved",
    source_article: str = "1",
) -> ConceptEntry:
    return ConceptEntry(
        concept_id=concept_id,
        law=law,
        canonical_ar=canonical_ar,
        aliases=(ConceptAlias(text=canonical_ar, language="ar"),),
        source_articles=(source_article,),
        evidence=(
            ConceptEvidence(
                chunk_id="chunk-1",
                article_number=source_article,
                matched_phrase=canonical_ar,
            ),
        ),
        status=status,
    )


def _match(entry: ConceptEntry) -> ConceptMatch:
    return ConceptMatch(entry=entry, matched_aliases=entry.aliases)


def _edge(
    source: str,
    target: str | None,
    *,
    law: str = "law_a",
) -> ConceptGraphEdge:
    return ConceptGraphEdge(
        source_concept_id=source,
        target_concept_id=target,
        law=law,
        source_article="1",
        target_article="2",
        relation="explicit_article_reference",
        chunk_id="chunk-1",
        evidence_phrase="المادة 2",
    )


def test_traversal_is_approved_only_one_hop_and_deduplicated() -> None:
    source = _entry("source", "المصدر")
    neighbor = _entry("neighbor", "الجار")
    second = _entry("second", "الثاني")
    candidate = _entry("candidate", "مرشح", status="candidate")
    other_law = _entry("other_law", "قانون آخر", law="law_b")
    registry = ConceptRegistry(
        schema_version=1,
        registry_version="test",
        created="2026-12-27",
        entries=(source, neighbor, second, candidate, other_law),
    )
    graph = ConceptGraph(
        schema_version=1,
        graph_version="test_graph",
        created="2026-12-27",
        source_registry_version="test",
        nodes=("source", "neighbor", "second", "candidate", "other_law"),
        edges=(
            _edge("source", "neighbor"),
            _edge("source", "neighbor"),
            _edge("source", "candidate"),
            _edge("source", "other_law"),
            _edge("neighbor", "second"),
            _edge("candidate", "neighbor"),
        ),
    )

    hops = traverse_concept_graph(
        [_match(source), _match(candidate)], registry=registry, graph=graph
    )
    assert [hop.source_concept_id for hop in hops] == ["source"]
    assert [hop.target_concept_id for hop in hops] == ["neighbor"]
    assert concept_graph_terms(hops) == ["الجار"]
    assert hops[0].summary()["evidence"] == {
        "chunk_id": "chunk-1",
        "phrase": "المادة 2",
    }

    # A separately matched concept can traverse its own one-hop edges, while
    # a newly added neighbor is not traversed recursively in the first call.
    direct_hops = traverse_concept_graph(
        [_match(source), _match(neighbor)], registry=registry, graph=graph
    )
    assert [hop.target_concept_id for hop in direct_hops] == ["second"]

    # A candidate source cannot enter traversal even if passed directly.
    candidate_hops = traverse_concept_graph(
        [_match(candidate)], registry=registry, graph=graph
    )
    assert candidate_hops == []

    real_registry = load_concept_registry()
    receipt = replace(
        real_registry.entry("admin_receipt"), status="approved"
    )
    principles = real_registry.entry("admin_general_principles")
    real_graph = ConceptGraph(
        schema_version=1,
        graph_version="test_graph",
        created="2026-12-27",
        source_registry_version="test",
        nodes=("admin_receipt", "admin_general_principles"),
        edges=(
            _edge(
                "admin_receipt",
                "admin_general_principles",
                law="administrative_procedures_law",
            ),
        ),
    )
    real_hops = traverse_concept_graph(
        [_match(receipt)],
        registry=replace(real_registry, entries=(receipt, principles)),
        graph=real_graph,
    )
    assert [hop.target_concept_id for hop in real_hops] == [
        "admin_general_principles"
    ]
    assert "المبادئ" in normalize_arabic(concept_graph_terms(real_hops)[0])


def _report(
    *,
    hit5_regressions: list[str],
    mrr_delta: float,
    hit5_delta: int = 0,
) -> dict[str, Any]:
    return {
        "hit_at_5_regressions": hit5_regressions,
        "deltas": {"hit_at_5": hit5_delta, "mrr": mrr_delta},
    }


def test_graph_gate_requires_no_hit5_or_aggregate_mrr_regression() -> None:
    neutral = graph_gate(
        _report(hit5_regressions=[], mrr_delta=0.0),
        _report(hit5_regressions=[], mrr_delta=0.0),
    )
    assert neutral["passed"] is True
    assert neutral["improved"] is False
    assert neutral["runtime_default"] is False

    improved = graph_gate(
        _report(hit5_regressions=[], mrr_delta=0.1, hit5_delta=1),
        _report(hit5_regressions=[], mrr_delta=0.0),
    )
    assert improved["passed"] is True
    assert improved["improved"] is True

    hit_regression = graph_gate(
        _report(hit5_regressions=["V001"], mrr_delta=0.2),
        _report(hit5_regressions=[], mrr_delta=0.0),
    )
    assert hit_regression["passed"] is False
    assert hit_regression["optional_flag_allowed"] is False

    mrr_regression = graph_gate(
        _report(hit5_regressions=[], mrr_delta=-0.001),
        _report(hit5_regressions=[], mrr_delta=0.0),
    )
    assert mrr_regression["passed"] is False


def test_graph_runtime_switch_is_default_off_and_env_documented() -> None:
    assert Settings.model_fields["rag_enable_concept_graph"].default is False
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "RAG_ENABLE_CONCEPT_GRAPH=false" in env_example


def test_committed_graph_evaluation_report_is_consistent() -> None:
    assert REPORT_PATH.exists()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    assert report["graph_version"] == "concept_graph.v1"
    assert report["graph"]["nodes"] == 30
    assert report["graph"]["provision_references"] > 0
    assert report["graph"]["concept_edges"] >= len(
        report["graph"]["approved_concept_edges"]
    )
    assert report["gate"]["passed"] is True
    assert report["gate"]["runtime_default"] is False
    for label in ("vocabulary", "natural"):
        combined = report["combined"][label]
        assert combined["expanded"]["hit_at_5"] >= combined["baseline"]["hit_at_5"]
        assert combined["deltas"]["mrr"] >= 0.0
        assert combined["hit_at_5_regressions"] == []
        assert combined["queries"]
        assert combined["baseline"]["queries"] == len(combined["queries"])
        assert combined["expanded"]["queries"] == len(combined["queries"])
