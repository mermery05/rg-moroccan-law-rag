"""Graph-lite loader and approved-only one-hop concept traversal.

The graph is a small JSON artifact of explicit article cross-references found
in concept source articles. Runtime traversal is deterministic, local, and
filtered by the live concept registry: only approved source and target
concepts participate. It never replaces the user query.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.arabic_text import normalize_arabic
from src.rag.concepts import (
    ConceptEntry,
    ConceptMatch,
    ConceptRegistry,
    load_concept_registry,
)

GRAPH_PATH = Path(__file__).with_name("concept_graph.v1.json")


@dataclass(frozen=True, slots=True)
class ConceptGraphEdge:
    """One explicit article reference extracted from a concept source article."""

    source_concept_id: str
    target_concept_id: str | None
    law: str
    source_article: str
    target_article: str
    relation: str
    chunk_id: str
    evidence_phrase: str

    def summary(self) -> dict[str, Any]:
        return {
            "source_concept_id": self.source_concept_id,
            "target_concept_id": self.target_concept_id,
            "law": self.law,
            "source_article": self.source_article,
            "target_article": self.target_article,
            "relation": self.relation,
            "evidence": {
                "chunk_id": self.chunk_id,
                "phrase": self.evidence_phrase,
            },
        }


@dataclass(frozen=True, slots=True)
class ConceptGraph:
    """Immutable view of a concept graph JSON file."""

    schema_version: int
    graph_version: str
    created: str
    source_registry_version: str
    nodes: tuple[str, ...]
    edges: tuple[ConceptGraphEdge, ...]
    path: Path | None = None


@dataclass(frozen=True, slots=True)
class ConceptGraphHop:
    """One approved traversal step from a matched concept to a neighbor."""

    source_concept_id: str
    target: ConceptEntry
    edge: ConceptGraphEdge

    @property
    def target_concept_id(self) -> str:
        return self.target.concept_id

    @property
    def target_term(self) -> str:
        return self.target.canonical_ar

    def summary(self) -> dict[str, Any]:
        return {
            "source_concept_id": self.source_concept_id,
            "target_concept_id": self.target_concept_id,
            "law": self.edge.law,
            "source_article": self.edge.source_article,
            "target_article": self.edge.target_article,
            "relation": self.edge.relation,
            "evidence": {
                "chunk_id": self.edge.chunk_id,
                "phrase": self.edge.evidence_phrase,
            },
        }


def _required_text(raw: dict[str, Any], key: str) -> str:
    value = str(raw.get(key) or "").strip()
    if not value:
        raise ValueError(f"Concept graph edge is missing {key}.")
    return value


def _parse_edge(raw: Any, *, nodes: frozenset[str]) -> ConceptGraphEdge:
    if not isinstance(raw, dict):
        raise ValueError("Concept graph edge must be an object.")
    source_id = _required_text(raw, "source_concept_id")
    raw_target = raw.get("target_concept_id")
    target_id: str | None = None
    if raw_target is not None:
        target_id = str(raw_target).strip()
        if not target_id:
            raise ValueError("Concept graph target_concept_id must be null or non-blank.")
    law = _required_text(raw, "law")
    source_article = _required_text(raw, "source_article")
    target_article = _required_text(raw, "target_article")
    relation = _required_text(raw, "relation")
    evidence = raw.get("evidence")
    if not isinstance(evidence, dict):
        raise ValueError("Concept graph edge evidence must be an object.")
    chunk_id = _required_text(evidence, "chunk_id")
    phrase = _required_text(evidence, "phrase")
    if source_id not in nodes:
        raise ValueError(f"Concept graph edge source node {source_id!r} is missing.")
    if target_id is not None and target_id not in nodes:
        raise ValueError(f"Concept graph edge target node {target_id!r} is missing.")
    if target_id == source_id:
        raise ValueError(f"Concept graph edge {source_id!r} is a self-loop.")
    return ConceptGraphEdge(
        source_concept_id=source_id,
        target_concept_id=target_id,
        law=law,
        source_article=source_article,
        target_article=target_article,
        relation=relation,
        chunk_id=chunk_id,
        evidence_phrase=phrase,
    )


@lru_cache(maxsize=8)
def _load_graph_file(path_str: str, mtime_ns: int) -> ConceptGraph:
    del mtime_ns  # Cache key only; the file is read once per version.
    path = Path(path_str)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Concept graph root must be a JSON object.")
    raw_nodes = payload.get("nodes")
    if not isinstance(raw_nodes, list):
        raise ValueError("Concept graph must contain a nodes list.")
    nodes: list[str] = []
    for raw_node in raw_nodes:
        if not isinstance(raw_node, dict):
            raise ValueError("Concept graph node must be an object.")
        node_id = str(raw_node.get("concept_id") or "").strip()
        if not node_id:
            raise ValueError("Concept graph node is missing concept_id.")
        nodes.append(node_id)
    if len(nodes) != len(set(nodes)):
        raise ValueError("Concept graph contains duplicate node concept_id values.")
    node_ids = frozenset(nodes)
    raw_edges = payload.get("edges")
    if not isinstance(raw_edges, list):
        raise ValueError("Concept graph must contain an edges list.")
    edges = tuple(_parse_edge(raw, nodes=node_ids) for raw in raw_edges)
    edge_keys = [
        (
            edge.source_concept_id,
            edge.target_concept_id,
            edge.law,
            edge.source_article,
            edge.target_article,
        )
        for edge in edges
    ]
    if len(edge_keys) != len(set(edge_keys)):
        raise ValueError("Concept graph contains duplicate edges.")
    return ConceptGraph(
        schema_version=int(payload.get("schema_version", 1)),
        graph_version=str(payload.get("graph_version") or ""),
        created=str(payload.get("created") or ""),
        source_registry_version=str(
            payload.get("source_registry_version") or ""
        ),
        nodes=tuple(nodes),
        edges=edges,
        path=path,
    )


def load_concept_graph(path: Path | str | None = None) -> ConceptGraph:
    """Load and cache the graph, invalidating when the file changes."""

    target = Path(path) if path is not None else GRAPH_PATH
    resolved = target.resolve()
    stat = resolved.stat()
    return _load_graph_file(str(resolved), stat.st_mtime_ns)


def clear_concept_graph_cache() -> None:
    """Clear the process-local graph cache (useful in tests)."""

    _load_graph_file.cache_clear()


def traverse_concept_graph(
    matches: Iterable[ConceptMatch],
    *,
    registry: ConceptRegistry | None = None,
    graph: ConceptGraph | None = None,
) -> list[ConceptGraphHop]:
    """Return approved one-hop neighbor concepts for direct concept matches.

    Traversal follows outgoing ``source_concept_id -> target_concept_id``
    edges only. Both endpoints must exist in the registry and be approved in
    the same law. Directly matched concepts and duplicate neighbor concepts
    are excluded from the returned path. Order: direct match order, graph edge
    order.
    """

    registry = registry or load_concept_registry()
    graph = graph or load_concept_graph()
    entries = registry.entries_by_id()

    direct_ids: list[str] = []
    seen_direct: set[str] = set()
    for match in matches:
        concept_id = match.concept_id
        entry = entries.get(concept_id)
        if entry is None or not entry.approved or concept_id in seen_direct:
            continue
        seen_direct.add(concept_id)
        direct_ids.append(concept_id)
    if not direct_ids:
        return []

    excluded = set(direct_ids)
    seen_pairs: set[tuple[str, str]] = set()
    hops: list[ConceptGraphHop] = []
    for source_id in direct_ids:
        source_entry = entries[source_id]
        for edge in graph.edges:
            if edge.source_concept_id != source_id:
                continue
            if edge.target_concept_id is None:
                continue
            target = entries.get(edge.target_concept_id)
            if target is None or not target.approved:
                continue
            if edge.law != source_entry.law or target.law != source_entry.law:
                continue
            if target.concept_id in excluded:
                continue
            pair = (source_id, target.concept_id)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            excluded.add(target.concept_id)
            hops.append(
                ConceptGraphHop(
                    source_concept_id=source_id,
                    target=target,
                    edge=edge,
                )
            )
    return hops


def concept_graph_terms(hops: Iterable[ConceptGraphHop]) -> list[str]:
    """Return unique canonical Arabic neighbor terms in hop order."""

    terms: list[str] = []
    seen: set[str] = set()
    for hop in hops:
        term = hop.target.canonical_ar.strip()
        normalized = normalize_arabic(term)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        terms.append(term)
    return terms
