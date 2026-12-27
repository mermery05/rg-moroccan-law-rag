"""Sample-based LLM document profiler for Moroccan legal PDFs.

Selects bounded representative page samples (beginning, middle, end, candidate
headings, and unusual/OCR-suspect pages), prompts the configured LLM for a
structured JSON profile, validates it against a strict Pydantic schema, and
caches the versioned profile artifact on disk.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, Field, ValidationError, model_validator

from src.arabic_text import normalize_arabic
from src.config import Settings
from src.ingestion.text_preprocessor import split_pages

logger = logging.getLogger(__name__)

PROFILE_VERSION = "1.0.0"

T = TypeVar("T", bound=BaseModel)

_HEADING_CUE = re.compile(
    r"(?:^\s*#{1,6}\s|"
    r"\b(?:الكتاب|الباب|القسم|الفرع|المادة|الفصل|التمهيد|المقدمة|ملحق)\b|"
    r"\b(?:Livre|Titre|Chapitre|Section|Sous-section|Article|Annexe)\b)",
    re.IGNORECASE | re.MULTILINE,
)
_NUMBER_FIRST_CUE = re.compile(
    r"^\s*[0-9\u0660-\u0669\u06f0-\u06f9]{1,4}(?:[-–][0-9]{1,3})?\s+(?:المادة|الفصل)\b",
    re.MULTILINE,
)
_OCR_SUSPECT_CUE = re.compile(
    r"\ufffd|(?:^|\s)(?:[\u0621-\u064a]\s){3,}[\u0621-\u064a](?:\s|$)|"
    r"[\u0600-\u06ff][A-Za-z]|[A-Za-z][\u0600-\u06ff]|[~^|\\`]{2,}"
)


class ProfilingError(RuntimeError):
    """Raised when LLM profiling fails or produces an invalid/ambiguous profile."""


class JsonCompleter(Protocol):
    """Minimal protocol matching src.rag.llm.GroqLLM.complete_json."""

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        response_model: type[T],
        max_tokens: int,
    ) -> T: ...


@dataclass(frozen=True, slots=True)
class SampleBudget:
    """Bounds controlling how much text is sent to the profiling LLM."""

    max_chars: int = 16000
    max_pages: int = 12
    max_chars_per_page: int = 2200


@dataclass(frozen=True, slots=True)
class DocumentSample:
    """A single bounded page sample with its selection reason."""

    page: int
    reason: str
    text: str
    char_count: int


class SampleEvidence(BaseModel):
    """Exact excerpt from a sampled page supporting a pattern or observation."""

    page: int = Field(ge=1)
    example: str = Field(min_length=1)


class HierarchyLevelSpec(BaseModel):
    """A structural hierarchy level observed or hypothesized in the document."""

    level_name: str = Field(min_length=1)
    canonical_level: str | None = None
    aliases: list[str] = Field(default_factory=list)
    rank: int = Field(ge=1, le=20)
    parent_level: str | None = None
    parent_canonical_level: str | None = None
    observed_patterns: list[str] = Field(default_factory=list)
    examples: list[SampleEvidence] = Field(default_factory=list)
    status: Literal["observed", "hypothesis"] = "observed"

    @model_validator(mode="after")
    def _require_evidence_when_observed(self) -> "HierarchyLevelSpec":
        if self.status == "observed" and not self.examples:
            raise ValueError(
                f"Observed hierarchy level '{self.level_name}' must include sample examples."
            )
        return self


class PatternSpec(BaseModel):
    """A structural, article, list, front-matter, or annex pattern."""

    pattern_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    regex_hint: str | None = None
    format_style: Literal["label_first", "number_first", "numbered", "lettered", "other"] = "other"
    examples: list[SampleEvidence] = Field(default_factory=list)
    status: Literal["observed", "hypothesis"] = "observed"

    @model_validator(mode="after")
    def _require_evidence_when_observed(self) -> "PatternSpec":
        if self.status == "observed" and not self.examples:
            raise ValueError(
                f"Observed pattern '{self.pattern_name}' must include sample examples."
            )
        return self


class ArtifactPattern(BaseModel):
    """Repeated header, footer, page number, or extraction artifact."""

    kind: Literal["repeated_header", "repeated_footer", "page_number", "ocr_artifact", "other"]
    description: str = Field(min_length=1)
    examples: list[SampleEvidence] = Field(default_factory=list)
    status: Literal["observed", "hypothesis"] = "observed"


class DocumentProfilePayload(BaseModel):
    """Schema requested directly from the LLM."""

    document_type: str = Field(min_length=1)
    language: Literal["ar", "fr", "bilingual", "unknown"]
    hierarchy_levels: list[HierarchyLevelSpec] = Field(default_factory=list)
    article_heading_patterns: list[PatternSpec] = Field(default_factory=list)
    paragraph_and_list_patterns: list[PatternSpec] = Field(default_factory=list)
    front_matter_patterns: list[PatternSpec] = Field(default_factory=list)
    annex_patterns: list[PatternSpec] = Field(default_factory=list)
    repeated_artifacts: list[ArtifactPattern] = Field(default_factory=list)
    special_cases_and_uncertainties: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _reject_empty_profile(self) -> "DocumentProfilePayload":
        if not self.hierarchy_levels and not self.article_heading_patterns:
            raise ValueError(
                "Profile is ambiguous/empty: neither hierarchy_levels nor "
                "article_heading_patterns were identified."
            )
        return self


class DocumentProfile(DocumentProfilePayload):
    """Versioned, cached document profile artifact."""

    profile_version: str = PROFILE_VERSION
    source_file: str
    content_hash: str
    sample_pages_used: list[int] = Field(default_factory=list)
    created_at: str


_PROFILER_SYSTEM_PROMPT = """You are a Moroccan legal document structure analyst.
Analyze ONLY the provided representative page samples and return a strict JSON object.

Rules:
1. Do NOT invent universal hierarchies. Report only what is supported by the samples.
2. Distinguish clearly between "observed" (with exact verbatim examples and page numbers from the samples) and "hypothesis" (uncertain or inferred beyond the samples).
3. Distinguish structural article headings (e.g., "المادة 5", "5 المادة", "الفصل 12", "Article 5") from:
   - numbered or lettered list items inside an article (e.g., "1.", "2.", "أ -", "- "), and
   - cross-references inside prose (e.g., "طبقا للمادة 5 أعلاه").
4. Capture alternative article formats if present (such as number-first headings like "12 المادة").
5. Identify front matter (Dahir/promulgation, amendment history), annexes, repeated headers/footers, and suspected OCR or extraction artifacts.
6. List any ambiguities or special cases in special_cases_and_uncertainties.

Return JSON matching this top-level shape:
{
  "document_type": "string (e.g. code, law, dahir, decree, unknown)",
  "language": "ar | fr | bilingual | unknown",
  "hierarchy_levels": [
    {
      "level_name": "string",
      "canonical_level": "book | title | part | section | chapter | branch | annex | law_title | promulgation_decree | document_root | other",
      "aliases": ["exact Arabic, French, or Latin heading tokens/phrases"],
      "rank": 1,
      "parent_level": "display name or null",
      "parent_canonical_level": "canonical parent or null",
      "observed_patterns": ["string"],
      "examples": [{"page": 1, "example": "exact text"}],
      "status": "observed | hypothesis"
    }
  ],
  "article_heading_patterns": [
    {
      "pattern_name": "string",
      "description": "string",
      "regex_hint": "optional regex or null",
      "format_style": "label_first | number_first | numbered | lettered | other",
      "examples": [{"page": 1, "example": "exact text"}],
      "status": "observed | hypothesis"
    }
  ],
  "paragraph_and_list_patterns": [...],
  "front_matter_patterns": [...],
  "annex_patterns": [...],
  "repeated_artifacts": [
    {
      "kind": "repeated_header | repeated_footer | page_number | ocr_artifact | other",
      "description": "string",
      "examples": [{"page": 1, "example": "exact text"}],
      "status": "observed | hypothesis"
    }
  ],
  "special_cases_and_uncertainties": ["string"]
}"""


def _safe_profile_path(cache_dir: Path, source_file: str) -> Path:
    safe = re.sub(r"[^\w\u0600-\u06ff.-]+", "_", Path(source_file).stem)[:80]
    digest = hashlib.sha1(source_file.encode("utf-8")).hexdigest()[:8]
    return cache_dir / f"{safe}-{digest}.profile.json"


def _compute_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def _truncate_page(text: str, max_chars: int) -> str:
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    half = max_chars // 2
    return f"{stripped[:half].rstrip()}\n...\n{stripped[-half:].lstrip()}"


def select_representative_samples(
    content: str,
    *,
    budget: SampleBudget | None = None,
) -> list[DocumentSample]:
    """Select bounded representative pages: beginning, middle, end, headings, OCR/unusual."""
    budget = budget or SampleBudget()
    pages = split_pages(content)
    if not pages:
        return []

    total = len(pages)
    selected_reasons: dict[int, list[str]] = {}

    def _mark(idx: int, reason: str) -> None:
        if 0 <= idx < total:
            selected_reasons.setdefault(idx, [])
            if reason not in selected_reasons[idx]:
                selected_reasons[idx].append(reason)

    # 1. Beginning, middle, end
    _mark(0, "beginning")
    if total > 1:
        _mark(1, "beginning")
    if total > 2:
        _mark(total // 2, "middle")
    if total > 3:
        _mark(total - 1, "end")
    if total > 4:
        _mark(total - 2, "end")

    # 2. Candidate headings (prioritize diverse pages including number-first)
    heading_candidates: list[tuple[int, int]] = []
    ocr_candidates: list[tuple[int, int]] = []
    for idx, (_, page_text) in enumerate(pages):
        norm = normalize_arabic(page_text)
        heading_hits = len(_HEADING_CUE.findall(page_text)) + len(_HEADING_CUE.findall(norm))
        if _NUMBER_FIRST_CUE.search(page_text) or _NUMBER_FIRST_CUE.search(norm):
            heading_hits += 5
        if heading_hits > 0:
            heading_candidates.append((heading_hits, idx))

        ocr_hits = len(_OCR_SUSPECT_CUE.findall(page_text))
        if ocr_hits > 0:
            ocr_candidates.append((ocr_hits, idx))

    for _, idx in sorted(heading_candidates, reverse=True)[:4]:
        _mark(idx, "candidate_headings")

    for _, idx in sorted(ocr_candidates, reverse=True)[:3]:
        _mark(idx, "unusual_or_ocr")

    samples: list[DocumentSample] = []
    used_chars = 0
    for idx in sorted(selected_reasons):
        if len(samples) >= budget.max_pages:
            break
        page_num, page_text = pages[idx]
        if not page_text.strip():
            continue
        remaining = budget.max_chars - used_chars
        if remaining <= 80:
            break
        page_limit = min(budget.max_chars_per_page, remaining)
        excerpt = _truncate_page(page_text, page_limit)
        samples.append(
            DocumentSample(
                page=page_num,
                reason=",".join(selected_reasons[idx]),
                text=excerpt,
                char_count=len(excerpt),
            )
        )
        used_chars += len(excerpt)

    return samples


def _build_user_prompt(source_file: str, total_pages: int, samples: list[DocumentSample]) -> str:
    blocks = [
        f"Source file: {source_file}",
        f"Total pages: {total_pages}",
        f"Sampled pages ({len(samples)}): {[s.page for s in samples]}",
        "",
    ]
    for sample in samples:
        blocks.append(f"=== PAGE {sample.page} (reason: {sample.reason}) ===")
        blocks.append(sample.text)
        blocks.append("")
    return "\n".join(blocks)


def _default_llm(settings: Settings) -> JsonCompleter:
    from src.rag.llm import GroqLLM

    return GroqLLM(settings)


def profile_document(
    content: str,
    *,
    source_file: str,
    settings: Settings | None = None,
    llm: JsonCompleter | None = None,
    cache_dir: Path | None = None,
    budget: SampleBudget | None = None,
    force: bool = False,
    max_tokens: int = 2500,
    extraction_version: str = "azure-di-v1",
) -> DocumentProfile:
    """Profile a document from representative samples and cache the versioned artifact."""
    if not content.strip():
        raise ProfilingError(f"Cannot profile empty document: {source_file}")

    resolved_cache_dir = cache_dir or (
        (settings.data_dir / "profiles") if settings is not None else Path("data/profiles")
    )
    cache_path = _safe_profile_path(resolved_cache_dir, source_file)
    content_hash = _compute_content_hash(f"{extraction_version}\n{content}")

    if cache_path.exists() and not force:
        try:
            cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
            cached = DocumentProfile.model_validate(cached_payload)
            if cached.profile_version == PROFILE_VERSION and cached.content_hash == content_hash:
                logger.info("Using cached document profile for %s.", source_file)
                return cached
        except (OSError, ValueError, ValidationError):
            logger.warning("Ignoring invalid or stale profile cache: %s", cache_path)

    pages = split_pages(content)
    samples = select_representative_samples(content, budget=budget)
    if not samples:
        raise ProfilingError(f"No non-empty representative samples found for {source_file}")

    client = llm
    if client is None:
        if settings is None:
            from src.config import get_settings

            settings = get_settings()
        client = _default_llm(settings)

    user_prompt = _build_user_prompt(source_file, len(pages), samples)
    try:
        payload = client.complete_json(
            system=_PROFILER_SYSTEM_PROMPT,
            user=user_prompt,
            response_model=DocumentProfilePayload,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        raise ProfilingError(f"LLM profiling failed for {source_file}: {exc}") from exc

    sampled_pages = {s.page for s in samples}
    for group in (
        payload.hierarchy_levels,
        payload.article_heading_patterns,
        payload.paragraph_and_list_patterns,
        payload.front_matter_patterns,
        payload.annex_patterns,
        payload.repeated_artifacts,
    ):
        for item in group:
            for ev in item.examples:
                if ev.page not in sampled_pages:
                    raise ProfilingError(
                        f"LLM cited unsampled page {ev.page} for '{getattr(item, 'level_name', getattr(item, 'pattern_name', getattr(item, 'kind', 'item')))}'."
                    )

    profile = DocumentProfile(
        **payload.model_dump(),
        profile_version=PROFILE_VERSION,
        source_file=source_file,
        content_hash=content_hash,
        sample_pages_used=sorted(sampled_pages),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp")
    tmp_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
    tmp_path.replace(cache_path)
    return profile
