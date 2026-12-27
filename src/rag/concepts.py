"""Versioned, corpus-grounded concept registry for Stage 1 retrieval.

The registry is intentionally small and explicit. Aliases only trigger a
concept; they never replace the user's wording. Runtime retrieval uses
``approved`` entries only and appends their corpus-attested canonical Arabic
phrase. Loading and matching are local, deterministic, and make no LLM calls.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.arabic_text import contains_arabic, normalize_arabic

REGISTRY_PATH = Path(__file__).with_name("concept_registry.v1.json")

ALLOWED_STATUSES = frozenset({"candidate", "approved", "rejected"})
ALLOWED_LANGUAGES = frozenset({"ar", "darija", "arabizi", "fr", "en"})

_LATIN_BOUNDARY_TEMPLATE = r"(?<![a-z0-9]){term}(?![a-z0-9])"
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class ConceptAlias:
    """One trigger phrase, tagged with its source language."""

    text: str
    language: str


@dataclass(frozen=True, slots=True)
class ConceptEvidence:
    """Corpus evidence proving that the canonical phrase is attested."""

    chunk_id: str
    article_number: str
    matched_phrase: str


@dataclass(frozen=True, slots=True)
class ConceptEntry:
    """One evaluated legal concept grounded in a specific law."""

    concept_id: str
    law: str
    canonical_ar: str
    aliases: tuple[ConceptAlias, ...]
    source_articles: tuple[str, ...]
    evidence: tuple[ConceptEvidence, ...]
    status: str = "candidate"
    decision: dict[str, Any] = field(default_factory=dict)

    @property
    def approved(self) -> bool:
        return self.status == "approved"


@dataclass(frozen=True, slots=True)
class ConceptRegistry:
    """Immutable view of a registry JSON file."""

    schema_version: int
    registry_version: str
    created: str
    entries: tuple[ConceptEntry, ...]
    path: Path | None = None

    def entry(self, concept_id: str) -> ConceptEntry:
        for entry in self.entries:
            if entry.concept_id == concept_id:
                return entry
        raise KeyError(concept_id)

    def entries_by_id(self) -> dict[str, ConceptEntry]:
        return {entry.concept_id: entry for entry in self.entries}

    def approved_entries(self) -> tuple[ConceptEntry, ...]:
        return tuple(entry for entry in self.entries if entry.approved)


@dataclass(frozen=True, slots=True)
class ConceptMatch:
    """A registry entry triggered by at least one alias in the input text."""

    entry: ConceptEntry
    matched_aliases: tuple[ConceptAlias, ...]

    @property
    def concept_id(self) -> str:
        return self.entry.concept_id

    @property
    def canonical_ar(self) -> str:
        return self.entry.canonical_ar


def _parse_alias(raw: Any, *, concept_id: str) -> ConceptAlias:
    if not isinstance(raw, dict):
        raise ValueError(f"Concept {concept_id!r} has a non-object alias.")
    text = str(raw.get("text") or "").strip()
    language = str(raw.get("language") or "").strip()
    if not text:
        raise ValueError(f"Concept {concept_id!r} has a blank alias.")
    if language not in ALLOWED_LANGUAGES:
        raise ValueError(
            f"Concept {concept_id!r} has unsupported alias language {language!r}."
        )
    return ConceptAlias(text=text, language=language)


def _parse_evidence(raw: Any, *, concept_id: str) -> ConceptEvidence:
    if not isinstance(raw, dict):
        raise ValueError(f"Concept {concept_id!r} has non-object evidence.")
    chunk_id = str(raw.get("chunk_id") or "").strip()
    article_number = str(raw.get("article_number") or "").strip()
    matched_phrase = str(raw.get("matched_phrase") or "").strip()
    if not chunk_id or not article_number or not matched_phrase:
        raise ValueError(f"Concept {concept_id!r} has incomplete evidence.")
    return ConceptEvidence(
        chunk_id=chunk_id,
        article_number=article_number,
        matched_phrase=matched_phrase,
    )


def _parse_entry(raw: Any) -> ConceptEntry:
    if not isinstance(raw, dict):
        raise ValueError("Registry entry must be an object.")
    concept_id = str(raw.get("concept_id") or "").strip()
    if not concept_id:
        raise ValueError("Registry entry is missing concept_id.")
    law = str(raw.get("law") or "").strip()
    canonical_ar = str(raw.get("canonical_ar") or "").strip()
    if not law or not canonical_ar:
        raise ValueError(f"Concept {concept_id!r} is missing law or canonical_ar.")
    raw_aliases = raw.get("aliases")
    if not isinstance(raw_aliases, list) or not raw_aliases:
        raise ValueError(f"Concept {concept_id!r} must define at least one alias.")
    aliases = tuple(
        _parse_alias(alias, concept_id=concept_id) for alias in raw_aliases
    )
    raw_articles = raw.get("source_articles")
    if not isinstance(raw_articles, list) or not raw_articles:
        raise ValueError(
            f"Concept {concept_id!r} must define at least one source article."
        )
    source_articles = tuple(str(article).strip() for article in raw_articles)
    if any(not article for article in source_articles):
        raise ValueError(f"Concept {concept_id!r} has a blank source article.")
    raw_evidence = raw.get("evidence")
    if not isinstance(raw_evidence, list) or not raw_evidence:
        raise ValueError(f"Concept {concept_id!r} must define corpus evidence.")
    evidence = tuple(
        _parse_evidence(item, concept_id=concept_id) for item in raw_evidence
    )
    status = str(raw.get("status") or "candidate").strip()
    if status not in ALLOWED_STATUSES:
        raise ValueError(
            f"Concept {concept_id!r} has unsupported status {status!r}."
        )
    raw_decision = raw.get("decision")
    decision = dict(raw_decision) if isinstance(raw_decision, dict) else {}
    return ConceptEntry(
        concept_id=concept_id,
        law=law,
        canonical_ar=canonical_ar,
        aliases=aliases,
        source_articles=source_articles,
        evidence=evidence,
        status=status,
        decision=decision,
    )


@lru_cache(maxsize=8)
def _load_registry_file(path_str: str, mtime_ns: int) -> ConceptRegistry:
    del mtime_ns  # Cache key only; the file is read once per version.
    path = Path(path_str)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Concept registry root must be a JSON object.")
    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, list):
        raise ValueError("Concept registry must contain an entries list.")
    entries = tuple(_parse_entry(item) for item in raw_entries)
    concept_ids = [entry.concept_id for entry in entries]
    if len(concept_ids) != len(set(concept_ids)):
        raise ValueError("Concept registry contains duplicate concept_id values.")
    return ConceptRegistry(
        schema_version=int(payload.get("schema_version", 1)),
        registry_version=str(payload.get("registry_version") or ""),
        created=str(payload.get("created") or ""),
        entries=entries,
        path=path,
    )


def load_concept_registry(path: Path | str | None = None) -> ConceptRegistry:
    """Load and cache the registry, invalidating when the file changes."""

    target = Path(path) if path is not None else REGISTRY_PATH
    resolved = target.resolve()
    stat = resolved.stat()
    return _load_registry_file(str(resolved), stat.st_mtime_ns)


def clear_concept_registry_cache() -> None:
    """Clear the process-local registry cache (useful in tests)."""

    _load_registry_file.cache_clear()


def _fold_latin(text: str) -> str:
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("`", "'")
    )
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )
    return _WHITESPACE.sub(" ", folded).strip()


def _alias_matches(query: str, folded_query: str, alias: ConceptAlias) -> bool:
    if contains_arabic(alias.text):
        normalized_alias = normalize_arabic(alias.text)
        return bool(normalized_alias) and normalized_alias in normalize_arabic(
            query
        )
    folded_alias = _fold_latin(alias.text)
    if not folded_alias:
        return False
    pattern = _LATIN_BOUNDARY_TEMPLATE.format(term=re.escape(folded_alias))
    return re.search(pattern, folded_query) is not None


def _status_filter(
    statuses: Collection[str] | str | None,
) -> frozenset[str] | None:
    if statuses is None:
        return None
    if isinstance(statuses, str):
        return frozenset({statuses})
    return frozenset(statuses)


def _law_filter(laws: Collection[str] | str | None) -> frozenset[str] | None:
    if laws is None:
        return None
    if isinstance(laws, str):
        return frozenset({laws})
    return frozenset(laws)


def match_concepts(
    text: str,
    registry: ConceptRegistry | None = None,
    *,
    laws: Collection[str] | str | None = None,
    statuses: Collection[str] | str | None = ("approved",),
) -> list[ConceptMatch]:
    """Return registry entries triggered by aliases in ``text``.

    Matching is deterministic: Arabic-script aliases use normalized Arabic
    substring matching (handling clitics and OCR spelling variants); Latin
    aliases use casefolded, accent-folded token-boundary matching. By default
    only ``approved`` entries participate. Pass ``statuses=None`` to match all
    statuses (used by offline evaluation).
    """

    if not text or not text.strip():
        return []
    registry = registry or load_concept_registry()
    allowed_statuses = _status_filter(statuses)
    allowed_laws = _law_filter(laws)
    folded_query = _fold_latin(text)
    matches: list[ConceptMatch] = []
    for entry in registry.entries:
        if allowed_statuses is not None and entry.status not in allowed_statuses:
            continue
        if allowed_laws is not None and entry.law not in allowed_laws:
            continue
        matched_aliases = tuple(
            alias
            for alias in entry.aliases
            if _alias_matches(text, folded_query, alias)
        )
        if matched_aliases:
            matches.append(
                ConceptMatch(entry=entry, matched_aliases=matched_aliases)
            )
    return matches


def concept_canonical_terms(matches: Iterable[ConceptMatch]) -> list[str]:
    """Return unique canonical Arabic phrases from matches, in input order."""

    terms: list[str] = []
    seen: set[str] = set()
    for match in matches:
        term = match.entry.canonical_ar.strip()
        normalized = normalize_arabic(term)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        terms.append(term)
    return terms


def expand_query_with_concepts(
    query: str,
    registry: ConceptRegistry | None = None,
    *,
    laws: Collection[str] | str | None = None,
    statuses: Collection[str] | str | None = ("approved",),
) -> tuple[str, list[str]]:
    """Append absent canonical phrases for matched concepts to ``query``.

    The original query is preserved verbatim. Canonical phrases already
    present (after Arabic normalization) and duplicate additions are skipped.
    Only approved entries match by default.
    """

    matches = match_concepts(
        query, registry, laws=laws, statuses=statuses
    )
    normalized_query = normalize_arabic(query)
    added: list[str] = []
    seen: set[str] = set()
    for term in concept_canonical_terms(matches):
        normalized = normalize_arabic(term)
        if normalized in normalized_query or normalized in seen:
            continue
        seen.add(normalized)
        added.append(term)
    if not added:
        return query, []
    return f"{query} {' '.join(added)}", added
