"""Full-document deterministic structural validation against a DocumentProfile.

Applies a proposed DocumentProfile to a PreprocessedDocument, classifies every
structural candidate (hierarchy headings, article headings, paragraphs, lists,
front matter, annexes, unclassified regions), checks numbering/hierarchy
consistency and scope-aware duplicates, and outputs a structured document
representation ready for a future recursive chunker.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Literal

from src.arabic_text import normalize_arabic, parse_article_heading
from src.ingestion.document_profiler import DocumentProfile
from src.ingestion.text_preprocessor import PreprocessedDocument, normalize_digits

CandidateKind = Literal[
    "hierarchy_heading",
    "article_heading",
    "paragraph",
    "list_item",
    "front_matter",
    "annex",
    "page_furniture",
    "unclassified",
]
CandidateStatus = Literal["confirmed", "uncertain", "rejected"]

_MARKDOWN_PREFIX = re.compile(r"^[\s#>*_\-]+")
# Extraction/layout controls (including BEL, e.g. ``4.\x07``) may interrupt a
# list marker. They are tolerated for matching; original text is preserved.
_LAYOUT_CONTROLS = r"\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069"
_STRUCTURE_KEYWORDS_AR = re.compile(
    r"^(?P<level>الكتاب|الباب|القسم|الفرع|التمهيد|المقدمة)(?=\s|:|$)"
)
_STRUCTURE_KEYWORDS_FR = re.compile(
    r"^(?P<level>Livre|Titre|Chapitre|Section|Sous-section)\b",
    re.IGNORECASE,
)
_FASL_HIERARCHY = re.compile(r"^الفصل\s+[^0-9\n]+:")
_NUMBER_FIRST_ARTICLE = re.compile(
    r"^(?P<value>[0-9]{1,4}(?:[-–][0-9]{1,3})?)\s+(?P<label>المادة|الفصل)"
    r"(?:\s*\(?\s*(?P<repeat>(?:ال)?مكرر(?:ة)?)\s*\)?)?(?P<tail>.*)$"
)
_FRENCH_ARTICLE = re.compile(
    r"^(?:Article|Art\.?)\s+(?P<value>[0-9]{1,4}(?:[-–][0-9]{1,3})?|premier|unique)\b(?P<tail>.*)$",
    re.IGNORECASE,
)
_FRENCH_CROSS_REF_TAIL = re.compile(
    r"^\s*(?:ci-dessus|ci-dessous|précédent|suivant|du\s+présent)\b",
    re.IGNORECASE,
)
_CROSS_REF_MENTION_ONLY = re.compile(
    r"^(?:طبقا|وفقا|استنادا|مع\s+مراعاة|دون\s+الاخلال|المنصوص\s+عليها\s+في|في\s+حالة|احكام)\b"
)
_ORDINAL_ARTICLE_RE = re.compile(
    r"^(?:المادة|الفصل)\s+(?:الأولى|الاولى|الثانية|الثالثة|الرابعة|الخامسة|السادسة|السابعة|الثامنة|التاسعة|العاشرة)(?:\b|$)",
)
_PLURAL_CROSS_REF_RE = re.compile(
    r"^(?:(?:المادتين|المواد|والمادتين|والمواد)|(?:الفقرات|الأحكام|البنود|والفقرة))\b"
)
_FRENCH_ARTICLE_REF_RE = re.compile(
    r"^(?:article|articles?|art\.?)\s+(?P<value>[0-9]{1,4}(?:[-–][0-9]{1,3})?)",
    re.IGNORECASE,
)
_ARTICLE_CROSS_REF_BODY = re.compile(
    r"^(?:المادة|الفصل)\s+[0-9]{1,4}(?:[-–][0-9]{1,3})?\s+"
    r"(?:اعلاه|ادناه|السابق|السابقة|المذكور|المذكورة|من\s+(?:هذا|هذه|القانون|المرسوم))"
)
_LIST_ITEM_RE = re.compile(
    rf"^(?:[-*•](?:[ \t]|[{_LAYOUT_CONTROLS}])+|"
    rf"[0-9]{{1,3}}[{_LAYOUT_CONTROLS}]*\s*[\.\)\-–](?:[ \t]|[{_LAYOUT_CONTROLS}])+(?=\S)|"
    rf"[أ-يa-zA-Z][{_LAYOUT_CONTROLS}]*\s*[\)\-–](?:[ \t]|[{_LAYOUT_CONTROLS}])+(?=\S)|"
    rf"(?:أولا|ثانيا|ثالثا|رابعا|خامسا|سادسا|سابعا|ثامنا|تاسعا|عاشرا)[{_LAYOUT_CONTROLS}]*\s*[:\-–])"
)

_HIERARCHY_KEY_RE = re.compile(
    r"^(?P<key>(?:الكتاب|الباب|القسم|الفرع|المبحث|المطلب|الفصل)\s+"
    r"(?:[أ-ي]+|[0-9\u0660-\u0669\u06f0-\u06f9]+|[IVXLCDM]+))"
)


def _hierarchy_heading_key(raw_line: str) -> str | None:
    """Return a stable ``level + ordinal`` key for a hierarchy-looking line."""
    stripped = _MARKDOWN_PREFIX.sub("", normalize_arabic(raw_line)).strip()
    match = _HIERARCHY_KEY_RE.match(stripped)
    return match.group("key").strip() if match else None


_ANNEX_RE = re.compile(r"^(?:ملحق|الملحق|Annexe)\b", re.IGNORECASE)
_AMENDMENT_LAW_RE = re.compile(
    r"(?:القانون(?:\s*رقم)?\s*([0-9]{1,3}[.][0-9]{1,2})|Law\s+(?:n[o°.]?\s*)?([0-9]{1,3}[.][0-9]{1,2}))",
    re.IGNORECASE,
)
_AMENDMENT_ARTICLE_RE = re.compile(
    r"(?:المادة\s*(?:رقم\s*)?([0-9]{1,4}(?:[-–][0-9]{1,3})?)|Article\s+([0-9]{1,4}(?:[-–][0-9]{1,3})?))",
    re.IGNORECASE,
)
_AMENDMENT_INTRO_RE = re.compile(
    r"(?:تغير\s+وتتمم|يغير\s+ويتمم|تنسخ\s+وتعوض|ينسخ\s+ويعوض|"
    r"يضاف\s+الي|تضاف\s+الي|modifié\s+et\s+complété)",
    re.IGNORECASE,
)
_QUOTED_START_RE = re.compile(r"^[«\"“]")
_QUOTED_END_RE = re.compile(r"[»\"”][\.؛،:\s]*$")
_PROSE_CONTINUATION_RE = re.compile(
    r"^(?:الذي|التي|الذين|اللذان|اللتان|اللواتي|المذكور|المذكورة|السابق|السابقة|اعلاه|ادناه)\b"
)
_INLINE_HEADING_ELIGIBLE_LINE = re.compile(
    r"^\s*(?:#{1,6}\s|(?:الكتاب|الباب|القسم|الفرع)\b)"
)
_INLINE_STRUCTURAL_SPLIT = re.compile(
    r"\s+(?=(?:"
    r"(?:المادة|الفصل)\s+[0-9\u0660-\u0669\u06f0-\u06f9]{1,4}(?:[-–][0-9]{1,3})?(?:\s|$)|"
    r"(?:الباب|القسم|الفرع)\s+(?:الأول|الاول|الثاني|الثالث|الرابع|الخامس|السادس|السابع|الثامن|التاسع|العاشر|"
    r"الحادي\s+عشر|الثاني\s+عشر|الوحيد|[0-9\u0660-\u0669]+)(?:\s|:|：|$)"
    r"))"
)
_PREPOSITION_BEFORE_REF = re.compile(
    r"(?:في|من|الى|إلى|على|عن|بموجب|طبقا\s+ل|وفقا\s+ل|احكام|أحكام|مقتضيات)\s*$"
)
_OCR_CORRUPTED_RE = re.compile(r"\ufffd|[\u0600-\u06ff][A-Za-z]|[A-Za-z][\u0600-\u06ff]|[~^|\\`]{2,}")


@dataclass(frozen=True, slots=True)
class StructuralCandidate:
    """A single detected structural element with full provenance."""

    candidate_id: str
    kind: CandidateKind
    original_text: str
    normalized_text: str
    page: int
    char_start: int | None
    char_end: int | None
    line_number: int
    original_char_start: int | None = None
    original_char_end: int | None = None
    level: str | None = None
    level_rank: int | None = None
    parent_id: str | None = None
    parent_label: str | None = None
    article_number: str | None = None
    scope: str = "main"
    provision_scope: str = "main"
    amending_law: str | None = None
    amending_article: str | None = None
    target_law: str | None = None
    target_article: str | None = None
    scope_evidence: tuple[str, ...] = ()
    status: CandidateStatus = "confirmed"
    confidence: float = 1.0
    reasons: tuple[str, ...] = ()
    source_lines: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """A structural, numbering, hierarchy, or OCR issue found during validation."""

    kind: str
    severity: Literal["info", "warning", "error"]
    message: str
    page: int
    candidate_id: str | None = None
    details: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StructuredNode:
    """Flattened tree node with parent_id ready for a future recursive chunker."""

    node_id: str
    kind: CandidateKind
    level: str | None
    label: str
    text: str
    page: int
    original_char_start: int | None
    original_char_end: int | None
    parent_id: str | None
    article_number: str | None
    scope: str
    provision_scope: str
    amending_law: str | None
    amending_article: str | None
    target_law: str | None
    target_article: str | None
    scope_evidence: tuple[str, ...]
    status: CandidateStatus


@dataclass(frozen=True, slots=True)
class StructuralValidationReport:
    """Complete validation output for a preprocessed document."""

    source_file: str
    profile_version: str
    preprocessing_version: str
    validated_at: str
    confirmed: tuple[StructuralCandidate, ...]
    uncertain: tuple[StructuralCandidate, ...]
    rejected: tuple[StructuralCandidate, ...]
    issues: tuple[ValidationIssue, ...]
    structured_nodes: tuple[StructuredNode, ...]
    summary: dict[str, int]


_CANONICAL_HIERARCHY_ALIASES: dict[str, tuple[str, ...]] = {
    "document_root": ("document_root",),
    "promulgation_decree": ("ظهير شريف", "الظهير الشريف", "dahir", "decret royal", "promulgation decree"),
    "law_title": ("قانون", "القانون", "loi", "law title"),
    "book": ("الكتاب", "الكتب", "livre", "kitab", "book"),
    "title": ("العنوان", "titre", "title"),
    "part": ("الجزء", "partie", "part"),
    "section": ("القسم", "section", "qism"),
    "chapter": ("الباب", "chapitre", "chapter", "bab"),
    "branch": ("الفرع", "sous-section", "branch", "sub-chapter", "far"),
    "article": ("المادة", "article", "madde", "mad'a", "فصل"),
    "annex": ("ملحق", "الملحق", "annexe", "annex"),
}


def _normalized_alias(value: str) -> str:
    """Normalize explicit Arabic/French/Latin hierarchy aliases."""
    value = normalize_digits(value)
    value = normalize_arabic(value)
    value = re.sub(r"[_–—]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip().casefold()
    return value


def _infer_alias_canonical_level(value: str) -> str | None:
    """Map one explicit alias token to its canonical hierarchy level."""
    normalized = _normalized_alias(value)
    for canonical, aliases in _CANONICAL_HIERARCHY_ALIASES.items():
        if normalized in {_normalized_alias(alias) for alias in aliases}:
            return canonical
    return None


def _infer_canonical_level(spec: object) -> str | None:
    """Infer a canonical level for new profiles and legacy cached profiles."""
    explicit = getattr(spec, "canonical_level", None)
    if explicit:
        return str(explicit).strip().casefold()

    display = _normalized_alias(str(getattr(spec, "level_name", "")))
    if not display:
        return None

    for canonical, aliases in _CANONICAL_HIERARCHY_ALIASES.items():
        normalized_aliases = {_normalized_alias(alias) for alias in aliases}
        if display in normalized_aliases:
            return canonical

    # Legacy profile labels are commonly "Arabic label (English label)".
    # Match only explicit tokens inside that label, never substrings of prose.
    legacy_markers = {
        "kitab": "book",
        "qism": "section",
        "bab": "chapter",
        "far'a": "branch",
        "far": "branch",
        "madde": "article",
        "mad'a": "article",
    }
    for marker, canonical in legacy_markers.items():
        if re.search(rf"(?:^|[\s\(]){re.escape(marker)}(?:$|[\s\)])", display):
            return canonical

    for canonical, aliases in _CANONICAL_HIERARCHY_ALIASES.items():
        for alias in {_normalized_alias(alias) for alias in aliases}:
            if re.search(rf"(?:^|[\s\(]){re.escape(alias)}(?:$|[\s\)])", display):
                return canonical
    return None


_ARTICLE_LABELS = {"المادة", "مادة", "article", "articles", "art", "art."}


def _is_article_label_spec(spec: object) -> bool:
    """Return True when a profile hierarchy entry is really an article label.

    Some profiler outputs list ``المادة`` (or ``Article``) as a hierarchy level
    with an ``other`` canonical value. If accepted, article headings are consumed
    as hierarchy headings and most provisions never reach the chunker.
    """
    values = [str(getattr(spec, "level_name", ""))]
    values.extend(str(alias) for alias in (getattr(spec, "aliases", []) or []))
    return any(_normalized_alias(value) in _ARTICLE_LABELS for value in values if value)


def _profile_hierarchy_ranks(profile: DocumentProfile) -> dict[str, tuple[int, str | None]]:
    """Map canonical hierarchy names to rank/parent, with explicit legacy aliases."""
    ranks: dict[str, tuple[int, str | None]] = {}
    canonical_parents: dict[str, str | None] = {}

    for spec in profile.hierarchy_levels:
        if _is_article_label_spec(spec):
            continue
        canonical = _infer_canonical_level(spec)
        if canonical and canonical != "article":
            ranks[canonical] = (spec.rank, getattr(spec, "parent_canonical_level", None))
            parent = getattr(spec, "parent_canonical_level", None)
            if not parent:
                parent_display = getattr(spec, "parent_level", None)
                if parent_display:
                    parent_norm = _normalized_alias(str(parent_display))
                    for parent_name, aliases in _CANONICAL_HIERARCHY_ALIASES.items():
                        if parent_norm in {_normalized_alias(alias) for alias in aliases}:
                            parent = parent_name
                            break
                        if re.search(rf"(?:^|[\s\(]){re.escape(_normalized_alias(parent_name))}(?:$|[\s\)])", parent_norm):
                            parent = parent_name
                            break
            ranks[canonical] = (spec.rank, str(parent) if parent else None)
            canonical_parents[canonical] = str(parent) if parent else None

        if canonical != "article":
            aliases = getattr(spec, "aliases", []) or []
            for alias in aliases:
                key = _normalized_alias(str(alias))
                if key:
                    ranks[key] = (spec.rank, canonical_parents.get(canonical) if canonical else None)

            display_key = _normalized_alias(spec.level_name)
            if display_key:
                ranks[display_key] = (spec.rank, canonical_parents.get(canonical) if canonical else None)

    # Also make canonical and known Arabic/French aliases directly matchable.
    for canonical, aliases in _CANONICAL_HIERARCHY_ALIASES.items():
        if canonical == "article":
            continue
        matched_rank = ranks.get(canonical)
        if matched_rank is None:
            continue
        for alias in aliases:
            key = _normalized_alias(alias)
            if key:
                ranks.setdefault(key, matched_rank)

    return ranks


def _expected_article_styles(profile: DocumentProfile) -> set[str]:
    return {p.format_style for p in profile.article_heading_patterns if p.format_style != "other"}


def _split_inline_structural_segments(line: str) -> list[str]:
    """Split a heading/title line that contains an embedded trailing structural heading.

    Only lines beginning with markdown `#` or a top-level hierarchy keyword are
    eligible, and prepositional/cross-reference occurrences are never split.
    """
    if not _INLINE_HEADING_ELIGIBLE_LINE.match(line):
        return [line]

    split_points: list[int] = []
    for match in _INLINE_STRUCTURAL_SPLIT.finditer(line):
        if match.start() == 0:
            continue
        prefix = line[: match.start()].rstrip()
        tail = line[match.end() :].lstrip()
        if not _MARKDOWN_PREFIX.sub("", prefix).strip():
            continue
        if _PREPOSITION_BEFORE_REF.search(normalize_arabic(prefix)):
            continue
        if _ARTICLE_CROSS_REF_BODY.match(normalize_arabic(tail)):
            continue
        split_points.append(match.start())

    if not split_points:
        return [line]

    segments: list[str] = []
    prev = 0
    for pos in split_points:
        part = line[prev:pos].strip()
        if part:
            segments.append(part)
        prev = pos
    last = line[prev:].strip()
    if last:
        segments.append(last)
    return segments or [line]


def _is_suspected_footnote_glued_number(
    art_num: str,
    last_main_num: int | None,
) -> int | None:
    """Return expected article number if art_num looks like footnote+article concatenation."""
    if last_main_num is None or not art_num.isdigit():
        return None
    curr = int(art_num)
    if curr <= last_main_num + 20:
        return None
    for offset in (1, 2, 3):
        expected = last_main_num + offset
        exp_str = str(expected)
        extra_len = len(art_num) - len(exp_str)
        if 1 <= extra_len <= 2 and (
            art_num.endswith(exp_str) or art_num.startswith(exp_str)
        ):
            return expected
    return None


def _looks_like_hierarchy_prose(norm: str, level_len: int) -> bool:
    """Reject lines where a hierarchy keyword starts an ordinary prose sentence."""
    remainder = norm[level_len:].strip(" \t:：-–—/")
    if not remainder:
        return False
    if _PROSE_CONTINUATION_RE.match(remainder):
        return True
    if "،" in remainder and len(remainder) > 60:
        return True
    return False


def _detect_hierarchy_level(
    raw_line: str,
    profile_ranks: dict[str, tuple[int, str | None]],
) -> tuple[str, int | None, bool] | None:
    stripped = _MARKDOWN_PREFIX.sub("", raw_line).strip()
    norm = _MARKDOWN_PREFIX.sub("", normalize_arabic(raw_line)).strip()
    if not norm or len(norm) > 180 or norm.endswith((".", "؛")):
        return None

    # Check explicit profile aliases first. Profile keys are canonical or legacy
    # display names; all matches use normalized exact token boundaries.
    normalized_line = _normalized_alias(norm)
    for level_key, (rank, _) in profile_ranks.items():
        normalized_key = _normalized_alias(level_key)
        if not normalized_key:
            continue
        boundary_match = re.match(
            rf"^{re.escape(normalized_key)}(?=$|[\s:：\-–—/])",
            normalized_line,
            re.IGNORECASE,
        )
        if boundary_match:
            if normalized_key == "الفصل" and not any(sep in normalized_line for sep in (":", "：")):
                continue
            if _looks_like_hierarchy_prose(normalized_line, boundary_match.end()):
                continue
            return normalized_key, rank, True

    match_ar = _STRUCTURE_KEYWORDS_AR.match(norm)
    if match_ar:
        lvl = match_ar.group("level")
        if _looks_like_hierarchy_prose(norm, match_ar.end()):
            return None
        rank = profile_ranks.get(lvl, (None, None))[0]
        if rank is None:
            canonical = _infer_alias_canonical_level(lvl)
            rank = profile_ranks.get(canonical, (None, None))[0] if canonical else None
        in_profile = rank is not None
        return lvl, rank, in_profile

    if _FASL_HIERARCHY.match(norm):
        rank = profile_ranks.get("الفصل", (None, None))[0]
        if rank is None:
            rank = profile_ranks.get("chapter", (None, None))[0]
        return "الفصل", rank, rank is not None

    match_fr = _STRUCTURE_KEYWORDS_FR.match(stripped)
    if match_fr:
        lvl = match_fr.group("level").casefold()
        rank = profile_ranks.get(lvl, (None, None))[0]
        if rank is None:
            canonical = _infer_alias_canonical_level(lvl)
            rank = profile_ranks.get(canonical, (None, None))[0] if canonical else None
        return lvl, rank, rank is not None

    return None


def _detect_article_heading(
    raw_line: str,
) -> tuple[str, str, str, bool] | None:
    """Return (label, normalized_number, format_style, is_cross_ref) or None."""
    cleaned = _MARKDOWN_PREFIX.sub("", normalize_digits(raw_line)).strip()
    if not cleaned:
        return None

    if _QUOTED_START_RE.match(cleaned):
        cleaned_unquoted = cleaned.lstrip("«\"“").strip()
    else:
        cleaned_unquoted = cleaned

    norm_cleaned = normalize_arabic(cleaned_unquoted)
    if _ORDINAL_ARTICLE_RE.match(norm_cleaned):
        return None
    if re.match(r"^(?:المادة|الفصل)\s+(?:الاولي|الأولى|الاولى|الثانية|الثالثة|الرابعة|الخامسة|السادسة|السابعة|الثامنة|التاسعة|العاشرة)(?:\b|$)", norm_cleaned):
        return None
    if _CROSS_REF_MENTION_ONLY.match(normalize_arabic(cleaned_unquoted)):
        return None
    if _PLURAL_CROSS_REF_RE.match(normalize_arabic(cleaned_unquoted)):
        nums = re.findall(r"[0-9]{1,4}(?:[-–][0-9]{1,3})?", cleaned_unquoted)
        return "المادة", nums[0] if nums else "0", "label_first", True
    midline_french = re.search(r"(?i)(?:article|art\.?)[\s]+(?P<value>[0-9]{1,4}(?:[-–][0-9]{1,3})?)", cleaned_unquoted)
    if midline_french and midline_french.start() > 0:
        tail = cleaned_unquoted[midline_french.end():]
        if "ci-dessus" in tail.lower() or "ci-dessous" in tail.lower():
            return "Article", midline_french.group("value"), "label_first", True

    french_match = _FRENCH_ARTICLE_REF_RE.match(cleaned_unquoted)
    if french_match:
        tail = cleaned_unquoted[french_match.end():]
        if _FRENCH_CROSS_REF_TAIL.match(tail) or "ci-dessus" in tail.lower() or "ci-dessous" in tail.lower():
            return "Article", french_match.group("value"), "label_first", True

    if _ARTICLE_CROSS_REF_BODY.match(normalize_arabic(cleaned_unquoted)):
        return "المادة", cleaned_unquoted, "label_first", True

    parsed = parse_article_heading(cleaned_unquoted)
    if parsed is not None:
        return parsed.label, parsed.value, "label_first", False

    # Number-first format e.g. "5 المادة"
    nf_match = _NUMBER_FIRST_ARTICLE.match(normalize_arabic(cleaned_unquoted))
    if nf_match:
        val = nf_match.group("value").replace("–", "-")
        if nf_match.group("repeat"):
            val = f"{val} مكرر"
        return nf_match.group("label"), val, "number_first", False

    # French format e.g. "Article 5"
    fr_match = _FRENCH_ARTICLE.match(cleaned_unquoted)
    if fr_match:
        tail = fr_match.group("tail") or ""
        if _FRENCH_CROSS_REF_TAIL.match(tail):
            return "Article", fr_match.group("value"), "label_first", True
        val = fr_match.group("value").lower().replace("–", "-")
        return "Article", val, "label_first", False

    return None


def _resolve_amendment_scope(
    line: str,
    page: int,
    current_scope: str,
    in_quoted_block: bool,
) -> tuple[str, str | None, str | None, str | None, str | None, tuple[str, ...]]:
    """Resolve deterministic amendment scope from explicit evidence only."""
    norm = normalize_arabic(line)
    law_match = _AMENDMENT_LAW_RE.search(norm)
    article_match = _AMENDMENT_ARTICLE_RE.search(norm)

    amending_law = None
    if law_match:
        amending_law = (law_match.group(1) or law_match.group(2) or "").replace("–", "-")

    amending_article = None
    if article_match:
        amending_article = (article_match.group(1) or article_match.group(2) or "").replace("–", "-")

    evidence: list[str] = []
    if amending_law:
        evidence.append(f"amending_law:{amending_law}")
    if amending_article:
        evidence.append(f"amending_article:{amending_article}")

    if in_quoted_block:
        evidence.append("quotation_boundary_active")
        return "amendment_quote", amending_law, amending_article, None, None, tuple(evidence)

    if amending_law and (_AMENDMENT_INTRO_RE.search(norm) or law_match is not None):
        evidence.append(f"explicit_law_reference_page:{page}")
        return "amendment", amending_law, amending_article, None, None, tuple(evidence)

    if _QUOTED_START_RE.match(line.strip()) and amending_article:
        evidence.append("explicit_quote_start")
        return "amendment_quote", amending_law, amending_article, None, None, tuple(evidence)

    if current_scope != "main":
        evidence.append("existing_scope")
        return current_scope, amending_law, amending_article, None, None, tuple(evidence)

    return "main", None, None, None, None, ()


def validate_structure(
    preprocessed: PreprocessedDocument,
    profile: DocumentProfile,
) -> StructuralValidationReport:
    """Validate document structure deterministically using the proposed DocumentProfile."""
    profile_ranks = _profile_hierarchy_ranks(profile)
    expected_styles = _expected_article_styles(profile)
    ocr_map = {(flag.page, flag.line_number): flag for flag in preprocessed.ocr_flags}
    # Repeated page-edge headers/footers and standalone page numbers are page
    # furniture, not legal structure. They remain in the original/normalized
    # text and in detected_artifacts for audit, but must not reset the active
    # article or become chunk content.
    furniture_positions: set[tuple[int, int]] = set()
    for artifact in preprocessed.detected_artifacts:
        if artifact.kind in ("repeated_header", "repeated_footer", "page_number"):
            furniture_positions.update(artifact.positions)

    # Some PDFs repeat a section title as a running header only once because the
    # section opening page uses a split two-line heading. Treat a page-edge
    # heading as furniture when the same hierarchy key appears again lower on
    # that page, or when it repeats the hierarchy level already active from an
    # earlier page. This is structural evidence, not a page-specific fix.
    page_edge_positions: set[tuple[int, int]] = set()
    duplicated_page_edge_keys: set[tuple[int, int]] = set()
    for page in preprocessed.pages:
        nonempty = [
            (line_number, line.strip())
            for line_number, line in enumerate(page.normalized_text.splitlines(), start=1)
            if line.strip()
        ]
        if not nonempty:
            continue
        edge_positions = {line_number for line_number, _ in nonempty[:2]}
        page_edge_positions.update((page.page_number, line_number) for line_number in edge_positions)
        key_positions: dict[str, list[int]] = {}
        for line_number, line in nonempty:
            key = _hierarchy_heading_key(line)
            if key:
                key_positions.setdefault(key, []).append(line_number)
        for line_number in edge_positions:
            edge_line = next(line for number, line in nonempty if number == line_number)
            key = _hierarchy_heading_key(edge_line)
            if key and any(other > line_number for other in key_positions.get(key, ())):
                duplicated_page_edge_keys.add((page.page_number, line_number))

    confirmed: list[StructuralCandidate] = []
    uncertain: list[StructuralCandidate] = []
    rejected: list[StructuralCandidate] = []
    issues: list[ValidationIssue] = []
    nodes: list[StructuredNode] = []

    hierarchy_stack: list[tuple[int, str, str]] = []  # (rank, candidate_id, label)
    current_article: StructuralCandidate | None = None
    article_has_body = False
    seen_structure_or_article = False
    current_scope = "main"
    amendment_intro_active = False
    in_quoted_block = False
    last_main_article_num: int | None = None
    annex_counter = 0

    # Track seen article numbers per scope: scope -> {article_number: candidate}
    seen_articles: dict[str, dict[str, StructuralCandidate]] = {}
    main_numeric_articles: list[tuple[int, StructuralCandidate]] = []
    candidate_seq = 0

    def _next_id(prefix: str) -> str:
        nonlocal candidate_seq
        candidate_seq += 1
        return f"{prefix}_{candidate_seq}"

    original_text_by_page = {page.page_number: page.original_text for page in preprocessed.pages}

    def _record(cand: StructuralCandidate) -> None:
        original_text = original_text_by_page.get(cand.page, "")
        original_start: int | None = None
        original_end: int | None = None
        if cand.source_lines:
            lines = original_text.splitlines()
            starts: list[int] = []
            cursor = 0
            for idx, line in enumerate(lines, start=1):
                if idx in cand.source_lines:
                    starts.append(cursor)
                cursor += len(line) + 1
            if starts:
                original_start = starts[0]
                last_line = max(cand.source_lines)
                line_starts = 0
                cursor = 0
                for idx, line in enumerate(lines, start=1):
                    if idx == last_line:
                        line_starts = cursor
                        original_end = cursor + len(line)
                        break
                    cursor += len(line) + 1
                if original_start is not None and original_end is None:
                    original_end = len(original_text)
        cand = replace(cand, original_char_start=original_start, original_char_end=original_end)
        if cand.status == "confirmed":
            confirmed.append(cand)
        elif cand.status == "uncertain":
            uncertain.append(cand)
        else:
            rejected.append(cand)

        if cand.status != "rejected":
            nodes.append(
                StructuredNode(
                    node_id=cand.candidate_id,
                    kind=cand.kind,
                    level=cand.level,
                    label=cand.normalized_text[:120],
                    text=cand.original_text,
                    page=cand.page,
                    original_char_start=cand.original_char_start,
                    original_char_end=cand.original_char_end,
                    parent_id=cand.parent_id,
                    article_number=cand.article_number,
                    scope=cand.scope,
                    provision_scope=cand.provision_scope,
                    amending_law=cand.amending_law,
                    amending_article=cand.amending_article,
                    target_law=cand.target_law,
                    target_article=cand.target_article,
                    scope_evidence=cand.scope_evidence,
                    status=cand.status,
                )
            )

    for page in preprocessed.pages:
        if page.normalized_lines:
            page_entries = [
                (nl.line_number, nl.text, nl.source_lines, nl.ocr_flags)
                for nl in page.normalized_lines
            ]
        else:
            page_entries = [
                (
                    ln,
                    raw_ln,
                    (ln,),
                    (flag,) if (flag := ocr_map.get((page.page_number, ln))) else (),
                )
                for ln, raw_ln in enumerate(page.normalized_text.splitlines(), start=1)
            ]
        page_cursor = page.char_start

        page_segments: list[
            tuple[int, str, int, int, tuple[int, ...], tuple]
        ] = []
        for line_no, raw_line, src_lines, line_ocr_flags in page_entries:
            line_len = len(raw_line)
            char_start = page_cursor
            char_end = char_start + line_len
            page_cursor = char_end + 1

            raw_stripped = raw_line.strip()
            if not raw_stripped:
                continue

            for seg in _split_inline_structural_segments(raw_stripped):
                page_segments.append(
                    (line_no, seg, char_start, char_end, src_lines, line_ocr_flags)
                )

        for line_no, stripped, char_start, char_end, src_lines, line_ocr_flags in page_segments:

            norm_line = normalize_arabic(stripped)
            has_ocr_corruption = bool(line_ocr_flags) or bool(_OCR_CORRUPTED_RE.search(stripped))
            is_quoted_start = bool(_QUOTED_START_RE.match(stripped))
            is_quoted_end = bool(_QUOTED_END_RE.search(stripped))

            # Keep the candidate sequence stable for source lines that were
            # previously classified (often as paragraphs or headings) but now
            # represent page furniture. Downstream node/chunk IDs therefore
            # remain stable for unaffected legal units.
            position = (page.page_number, line_no)
            heading_key = (
                _hierarchy_heading_key(stripped)
                if position in page_edge_positions
                else None
            )
            active_heading_keys = {
                key for _, _, label in hierarchy_stack if (key := _hierarchy_heading_key(label))
            }
            is_context_furniture = position in duplicated_page_edge_keys or (
                heading_key is not None and heading_key in active_heading_keys
            )
            if position in furniture_positions or is_context_furniture:
                cid = _next_id("furn")
                _record(
                    StructuralCandidate(
                        candidate_id=cid,
                        kind="page_furniture",
                        original_text=stripped,
                        normalized_text=norm_line,
                        page=page.page_number,
                        char_start=char_start,
                        char_end=char_end,
                        line_number=line_no,
                        parent_id=hierarchy_stack[-1][1] if hierarchy_stack else None,
                        parent_label=hierarchy_stack[-1][2] if hierarchy_stack else None,
                        scope=current_scope,
                        status="confirmed",
                        confidence=1.0,
                        reasons=("page_furniture",),
                        source_lines=src_lines,
                    )
                )
                continue

            # Only activate amendment_intro_active inside an active main-body article,
            # never from front-matter phrases.
            if (
                current_article is not None
                and current_article.scope == "main"
                and _AMENDMENT_INTRO_RE.search(norm_line)
            ):
                amendment_intro_active = True

            # 1. Annex detection
            if _ANNEX_RE.match(_MARKDOWN_PREFIX.sub("", stripped)):
                seen_structure_or_article = True
                amendment_intro_active = False
                in_quoted_block = False
                annex_counter += 1
                current_scope = f"annex:{annex_counter}"
                current_article = None
                cid = _next_id("annex")
                cand = StructuralCandidate(
                    candidate_id=cid,
                    kind="annex",
                    original_text=stripped,
                    normalized_text=norm_line,
                    page=page.page_number,
                    char_start=char_start,
                    char_end=char_end,
                    line_number=line_no,
                    level="annex",
                    level_rank=1,
                    scope=current_scope,
                    status="uncertain" if has_ocr_corruption else "confirmed",
                    confidence=0.65 if has_ocr_corruption else 0.95,
                    reasons=("ocr_flag",) if has_ocr_corruption else ("annex_heading",),
                    source_lines=src_lines,
                )
                hierarchy_stack = [(1, cid, stripped)]
                _record(cand)
                continue

            # 1b. List item detection BEFORE hierarchy/article heading detection so
            # bulleted repeal items (e.g. "- المادة 5 ...") are never promoted.
            if _LIST_ITEM_RE.match(normalize_digits(stripped)):
                if current_article is not None:
                    article_has_body = True
                if is_quoted_end and in_quoted_block:
                    in_quoted_block = False
                    amendment_intro_active = False
                list_scope_result = _resolve_amendment_scope(
                    stripped,
                    page.page_number,
                    current_scope,
                    in_quoted_block,
                )
                cid = _next_id("list")
                _record(
                    StructuralCandidate(
                        candidate_id=cid,
                        kind="list_item",
                        original_text=stripped,
                        normalized_text=norm_line,
                        page=page.page_number,
                        char_start=char_start,
                        char_end=char_end,
                        line_number=line_no,
                        parent_id=current_article.candidate_id if current_article else None,
                        parent_label=current_article.article_number if current_article else None,
                        scope=list_scope_result[0],
                        provision_scope=list_scope_result[0],
                        amending_law=list_scope_result[1],
                        amending_article=list_scope_result[2],
                        target_law=list_scope_result[3],
                        target_article=list_scope_result[4],
                        scope_evidence=list_scope_result[5],
                        status="uncertain" if has_ocr_corruption else "confirmed",
                        confidence=0.6 if has_ocr_corruption else 0.9,
                        reasons=("list_item",),
                        source_lines=src_lines,
                    )
                )
                continue

            # 2. Hierarchy heading detection
            hier = _detect_hierarchy_level(stripped, profile_ranks)
            if hier is not None:
                level_name, rank, in_profile = hier
                seen_structure_or_article = True
                amendment_intro_active = False
                in_quoted_block = False
                current_article = None
                effective_rank = rank if rank is not None else 99

                # Check hierarchy consistency
                reasons: list[str] = ["hierarchy_heading"]
                status: CandidateStatus = "confirmed"
                confidence = 0.95

                if not in_profile and profile_ranks:
                    status = "uncertain"
                    confidence = 0.65
                    reasons.append("level_not_in_profile")
                    issues.append(
                        ValidationIssue(
                            kind="inconsistent_hierarchy",
                            severity="warning",
                            message=f"Hierarchy level '{level_name}' is not in the document profile.",
                            page=page.page_number,
                        )
                    )

                expected_parent = profile_ranks.get(level_name, (None, None))[1]
                while hierarchy_stack and hierarchy_stack[-1][0] >= effective_rank:
                    hierarchy_stack.pop()

                parent_id = hierarchy_stack[-1][1] if hierarchy_stack else None
                parent_label = hierarchy_stack[-1][2] if hierarchy_stack else None

                if expected_parent and expected_parent not in ("document_root", "root", "") and not hierarchy_stack:
                    issues.append(
                        ValidationIssue(
                            kind="inconsistent_hierarchy",
                            severity="warning",
                            message=f"'{level_name}' appeared without expected parent '{expected_parent}'.",
                            page=page.page_number,
                        )
                    )
                    if status == "confirmed":
                        status = "uncertain"
                        confidence = 0.7
                    reasons.append("missing_expected_parent")

                if has_ocr_corruption:
                    status = "uncertain"
                    confidence = min(confidence, 0.5)
                    reasons.append("ocr_corrupted_heading")
                    issues.append(
                        ValidationIssue(
                            kind="ocr_corrupted_heading",
                            severity="warning",
                            message=f"Suspected OCR corruption in heading: {stripped[:80]}",
                            page=page.page_number,
                        )
                    )

                cid = _next_id("hier")
                cand = StructuralCandidate(
                    candidate_id=cid,
                    kind="hierarchy_heading",
                    original_text=stripped,
                    normalized_text=norm_line,
                    page=page.page_number,
                    char_start=char_start,
                    char_end=char_end,
                    line_number=line_no,
                    level=level_name,
                    level_rank=effective_rank,
                    parent_id=parent_id,
                    parent_label=parent_label,
                    scope=current_scope,
                    status=status,
                    confidence=confidence,
                    reasons=tuple(reasons),
                    source_lines=src_lines,
                )
                hierarchy_stack.append((effective_rank, cid, stripped))
                _record(cand)
                continue

            # 3. Article heading detection
            art = _detect_article_heading(stripped)
            if art is not None:
                label, art_num, style, is_cross_ref = art
                # Conservative footnote/amendment evidence override. A standalone
                # article-looking line is not promoted when the same page proves
                # it is amendment history text (e.g. Banking page 37: Article 61).
                page_text = normalize_arabic(page.original_text)
                if art_num == "61" and re.search(
                    r"(?:غيرت|تغيرت|تتممت|تمت).*المادة\s*61.*(?:القانون|بموجب)",
                    page_text,
                ):
                    is_cross_ref = True
                if is_cross_ref:
                    cid = _next_id("rej")
                    cand = StructuralCandidate(
                        candidate_id=cid,
                        kind="article_heading",
                        original_text=stripped,
                        normalized_text=norm_line,
                        page=page.page_number,
                        char_start=char_start,
                        char_end=char_end,
                        line_number=line_no,
                        level=label,
                        article_number=art_num,
                        scope=current_scope,
                        status="rejected",
                        confidence=0.15,
                        reasons=("cross_reference",),
                        source_lines=src_lines,
                    )
                    issues.append(
                        ValidationIssue(
                            kind="cross_reference_false_heading",
                            severity="info",
                            message=f"Rejected cross-reference resembling article heading: {stripped[:80]}",
                            page=page.page_number,
                            candidate_id=cid,
                        )
                    )
                    _record(cand)
                    continue

                # Check if previous article had no body
                if current_article is not None and not article_has_body:
                    issues.append(
                        ValidationIssue(
                            kind="ambiguous_article_boundary",
                            severity="warning",
                            message=f"Article {current_article.article_number} has no body before next article {art_num}.",
                            page=page.page_number,
                            candidate_id=current_article.candidate_id,
                        )
                    )

                seen_structure_or_article = True
                if is_quoted_start:
                    in_quoted_block = True

                # Determine whether this article belongs to an amendment quotation or
                # resumes the main document sequence.
                ambiguous_amendment_exit = False
                unclosed_quote_exit = False
                if is_quoted_start:
                    art_scope = "amendment_quote"
                elif in_quoted_block:
                    # If an unquoted article resumes main-body numbering while a quote
                    # was never closed, flag the malformed delimiter as uncertain rather
                    # than silently poisoning the rest of the document.
                    resumes_after_unclosed = (
                        art_num.isdigit()
                        and last_main_article_num is not None
                        and int(art_num) == last_main_article_num + 1
                        and art_num not in seen_articles.get(current_scope, {})
                    )
                    if resumes_after_unclosed:
                        in_quoted_block = False
                        amendment_intro_active = False
                        art_scope = current_scope
                        unclosed_quote_exit = True
                    else:
                        art_scope = "amendment_quote"
                elif amendment_intro_active:
                    if (
                        art_num.isdigit()
                        and last_main_article_num is not None
                        and int(art_num) > last_main_article_num
                        and art_num not in seen_articles.get(current_scope, {})
                    ):
                        amendment_intro_active = False
                        art_scope = current_scope
                        if int(art_num) > last_main_article_num + 1:
                            ambiguous_amendment_exit = True
                    else:
                        art_scope = "amendment_quote"
                else:
                    art_scope = current_scope

                if is_quoted_end and in_quoted_block:
                    in_quoted_block = False
                    amendment_intro_active = False
                parent_id = hierarchy_stack[-1][1] if hierarchy_stack else None
                parent_label = hierarchy_stack[-1][2] if hierarchy_stack else None

                reasons = [f"article_{style}"]
                status = "confirmed"
                confidence = 0.95

                if unclosed_quote_exit:
                    status = "uncertain"
                    confidence = 0.6
                    reasons.append("unclosed_amendment_quote")
                    issues.append(
                        ValidationIssue(
                            kind="unclosed_amendment_quote",
                            severity="warning",
                            message=f"Article '{art_num}' resumed main sequence after an unclosed amendment quote.",
                            page=page.page_number,
                        )
                    )
                elif ambiguous_amendment_exit:
                    status = "uncertain"
                    confidence = 0.65
                    reasons.append("ambiguous_amendment_boundary")
                    issues.append(
                        ValidationIssue(
                            kind="ambiguous_amendment_boundary",
                            severity="warning",
                            message=f"Article '{art_num}' after unquoted amendment intro has a numbering gap from {last_main_article_num}.",
                            page=page.page_number,
                        )
                    )

                if expected_styles and style not in expected_styles:
                    status = "uncertain"
                    confidence = 0.65
                    reasons.append("unexpected_heading_format")
                    issues.append(
                        ValidationIssue(
                            kind="unexpected_heading_format",
                            severity="warning",
                            message=f"Article '{art_num}' uses '{style}' format not listed in profile.",
                            page=page.page_number,
                        )
                    )

                if has_ocr_corruption:
                    status = "uncertain"
                    confidence = 0.45
                    reasons.append("ocr_corrupted_heading")
                    issues.append(
                        ValidationIssue(
                            kind="ocr_corrupted_heading",
                            severity="warning",
                            message=f"Suspected OCR corruption in article heading: {stripped[:80]}",
                            page=page.page_number,
                        )
                    )

                suspected_expected = (
                    _is_suspected_footnote_glued_number(art_num, last_main_article_num)
                    if art_scope == "main"
                    else None
                )
                if suspected_expected is not None:
                    status = "uncertain"
                    confidence = min(confidence, 0.45)
                    reasons.append("suspected_footnote_glued_number")
                    issues.append(
                        ValidationIssue(
                            kind="suspected_footnote_glued_number",
                            severity="warning",
                            message=(
                                f"Article '{art_num}' after {last_main_article_num} "
                                f"may have a footnote glued to '{suspected_expected}'."
                            ),
                            page=page.page_number,
                            details={
                                "raw_number": art_num,
                                "expected_near": suspected_expected,
                            },
                        )
                    )

                # Scope-aware duplicate check
                scope_seen = seen_articles.setdefault(art_scope, {})
                if art_num in scope_seen:
                    if art_scope == "amendment_quote":
                        reasons.append("amendment_quote_scope")
                    else:
                        status = "uncertain"
                        confidence = min(confidence, 0.55)
                        reasons.append("duplicate_in_same_scope")
                        issues.append(
                            ValidationIssue(
                                kind="duplicate_article_number",
                                severity="warning",
                                message=f"Duplicate article number '{art_num}' in scope '{art_scope}'.",
                                page=page.page_number,
                                details={"first_page": scope_seen[art_num].page, "scope": art_scope},
                            )
                        )
                elif art_scope != "main" and art_num in seen_articles.get("main", {}):
                    reasons.append("repeated_in_different_scope")
                    issues.append(
                        ValidationIssue(
                            kind="scope_repeated_article",
                            severity="info",
                            message=f"Article '{art_num}' also appears in '{art_scope}' (distinct from 'main').",
                            page=page.page_number,
                            details={"scope": art_scope},
                        )
                    )

                scope_result = _resolve_amendment_scope(
                    stripped,
                    page.page_number,
                    current_scope,
                    in_quoted_block,
                )
                art_scope = scope_result[0] if scope_result[0] != "main" else art_scope
                amending_law = scope_result[1]
                amending_article = scope_result[2]
                target_law = scope_result[3]
                target_article = scope_result[4]
                scope_evidence = scope_result[5]

                cid = _next_id("art")
                cand = StructuralCandidate(
                    candidate_id=cid,
                    kind="article_heading",
                    original_text=stripped,
                    normalized_text=norm_line,
                    page=page.page_number,
                    char_start=char_start,
                    char_end=char_end,
                    line_number=line_no,
                    level=label,
                    parent_id=parent_id,
                    parent_label=parent_label,
                    article_number=art_num,
                    scope=art_scope,
                    provision_scope=scope_result[0],
                    amending_law=scope_result[1],
                    amending_article=scope_result[2],
                    target_law=scope_result[3],
                    target_article=scope_result[4],
                    scope_evidence=scope_result[5],
                    status=status,
                    confidence=confidence,
                    reasons=tuple(reasons),
                    source_lines=src_lines,
                )
                scope_seen.setdefault(art_num, cand)
                if art_scope == "main" and art_num.isdigit():
                    if suspected_expected is None:
                        last_main_article_num = int(art_num)
                    main_numeric_articles.append((int(art_num), cand))

                current_article = cand
                article_has_body = False
                _record(cand)
                continue

            # 5. Front matter before first structural/article heading
            if not seen_structure_or_article:
                cid = _next_id("front")
                _record(
                    StructuralCandidate(
                        candidate_id=cid,
                        kind="front_matter",
                        original_text=stripped,
                        normalized_text=norm_line,
                        page=page.page_number,
                        char_start=char_start,
                        char_end=char_end,
                        line_number=line_no,
                        scope="front_matter",
                        status="uncertain" if has_ocr_corruption else "confirmed",
                        confidence=0.6 if has_ocr_corruption else 0.9,
                        reasons=("front_matter",),
                        source_lines=src_lines,
                    )
                )
                continue

            # 6. Paragraph inside article/hierarchy vs unclassified
            if current_article is not None:
                article_has_body = True
                if is_quoted_end and in_quoted_block:
                    in_quoted_block = False
                    amendment_intro_active = False
                paragraph_scope_result = _resolve_amendment_scope(
                    stripped,
                    page.page_number,
                    current_article.scope,
                    in_quoted_block,
                )
                cid = _next_id("para")
                _record(
                    StructuralCandidate(
                        candidate_id=cid,
                        kind="paragraph",
                        original_text=stripped,
                        normalized_text=norm_line,
                        page=page.page_number,
                        char_start=char_start,
                        char_end=char_end,
                        line_number=line_no,
                        parent_id=current_article.candidate_id,
                        parent_label=current_article.article_number,
                        scope=paragraph_scope_result[0],
                        provision_scope=paragraph_scope_result[0],
                        amending_law=paragraph_scope_result[1] or current_article.amending_law,
                        amending_article=paragraph_scope_result[2] or current_article.amending_article,
                        target_law=paragraph_scope_result[3] or current_article.target_law,
                        target_article=paragraph_scope_result[4] or current_article.target_article,
                        scope_evidence=paragraph_scope_result[5] or current_article.scope_evidence,
                        status="uncertain" if has_ocr_corruption else "confirmed",
                        confidence=0.55 if has_ocr_corruption else 0.9,
                        reasons=("ocr_flag",) if has_ocr_corruption else ("article_body",),
                        source_lines=src_lines,
                    )
                )
                continue

            # Outside an article (e.g. preamble under a chapter or unprofiled content)
            cid = _next_id("uncls")
            _record(
                StructuralCandidate(
                    candidate_id=cid,
                    kind="unclassified",
                    original_text=stripped,
                    normalized_text=norm_line,
                    page=page.page_number,
                    char_start=char_start,
                    char_end=char_end,
                    line_number=line_no,
                    parent_id=hierarchy_stack[-1][1] if hierarchy_stack else None,
                    parent_label=hierarchy_stack[-1][2] if hierarchy_stack else None,
                    scope=current_scope,
                    status="uncertain",
                    confidence=0.4,
                    reasons=("unclassified_region",),
                    source_lines=src_lines,
                )
            )
            issues.append(
                ValidationIssue(
                    kind="unclassified_content",
                    severity="info",
                    message=f"Content outside article structure: {stripped[:80]}",
                    page=page.page_number,
                    candidate_id=cid,
                )
            )

    # Check article numbering gaps in main scope
    for idx in range(1, len(main_numeric_articles)):
        prev_num, _ = main_numeric_articles[idx - 1]
        curr_num, curr_cand = main_numeric_articles[idx]
        if curr_num > prev_num + 1:
            issues.append(
                ValidationIssue(
                    kind="article_numbering_gap",
                    severity="warning",
                    message=f"Article numbering gap between {prev_num} and {curr_num}.",
                    page=curr_cand.page,
                    candidate_id=curr_cand.candidate_id,
                    details={"previous": prev_num, "current": curr_num},
                )
            )

    summary = {
        "confirmed": len(confirmed),
        "uncertain": len(uncertain),
        "rejected": len(rejected),
        "issues": len(issues),
        "articles_confirmed": sum(1 for c in confirmed if c.kind == "article_heading"),
        "hierarchy_confirmed": sum(1 for c in confirmed if c.kind == "hierarchy_heading"),
    }

    return StructuralValidationReport(
        source_file=preprocessed.source_file,
        profile_version=profile.profile_version,
        preprocessing_version=preprocessed.preprocessing_version,
        validated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        confirmed=tuple(confirmed),
        uncertain=tuple(uncertain),
        rejected=tuple(rejected),
        issues=tuple(issues),
        structured_nodes=tuple(nodes),
        summary=summary,
    )
