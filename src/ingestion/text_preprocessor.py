"""Conservative, traceable text preprocessing for extracted legal documents.

Preserves the original extracted text verbatim while producing:
1. A conservatively normalized representation (whitespace and obvious soft
   line-wrapping only, with every transformation recorded).
2. A matching representation with Arabic/Western digit and character
   normalization for deterministic pattern matching.
3. Detected repeated headers, footers, page numbers, and suspected OCR issues,
   all flagged without deleting uncertain legal content.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.arabic_text import normalize_arabic

PREPROCESSING_VERSION = "1.0.0"

_PAGE_MARKER = re.compile(r"\[\[PDF_PAGE:(\d+)\]\]")
_HORIZONTAL_SPACES = re.compile(r"[ \t\u00a0]+")
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")
_STANDALONE_PAGE_NUMBER = re.compile(
    r"^(?:[-–—*\s]*(?:صفحة|ص|page|p\.?)?\s*[0-9\u0660-\u0669\u06f0-\u06f9]{1,4}\s*[-–—*\s]*)$",
    re.IGNORECASE,
)
# Zero-width and C0 layout controls that PDF extractors inject around list
# markers. They are ignored for matching only; the source text is untouched.
_LAYOUT_CONTROLS = r"\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069"
_MARKDOWN_OR_HEADING_LINE = re.compile(
    rf"^\s*(?:#{{1,6}}\s|[-*•]\s|"
    rf"[0-9\u0660-\u0669\u06f0-\u06f9]{{1,3}}[{_LAYOUT_CONTROLS}]*\s*[\.\-\)\:](?:[ \t]|[{_LAYOUT_CONTROLS}])+|"
    rf"[أ-يa-zA-Z]\s*[\)\-–\.]\s|"
    rf"(?:أولا|ثانيا|ثالثا|رابعا|خامسا|سادسا|سابعا|ثامنا|تاسعا|عاشرا)\s*[:\-–]|"
    rf"(?:المادة|الفصل|الباب|الكتاب|القسم|الفرع|التمهيد|المقدمة|ملحق|الملحق|"
    rf"Article|Chapitre|Section|Sous-section|Titre|Livre|Annexe)\b)",
    re.IGNORECASE,
)
_NUMBER_FIRST_HEADING_LINE = re.compile(
    r"^\s*[0-9\u0660-\u0669\u06f0-\u06f9]{1,4}(?:[-–][0-9]{1,3})?\s+(?:المادة|الفصل)\b"
)
_TERMINAL_PUNCTUATION = (".", ":", "؛", "!", "?", "،", ")", "»", '"')
_MIN_WRAP_LINE_CHARS = 45
_OCR_REPLACEMENT_CHAR = re.compile(r"\ufffd")
_OCR_SPACED_ARABIC = re.compile(r"(?:^|\s)(?:[\u0621-\u064a]\s){3,}[\u0621-\u064a](?:\s|$)")
_OCR_MIXED_TOKEN = re.compile(r"[\u0600-\u06ff][A-Za-z]|[A-Za-z][\u0600-\u06ff]")
_ARABIC_PROCLITIC_ROMAN_NUMERAL = re.compile(
    r"(?<![\u0600-\u06ff])[وفبكل][IVXLCDM]+(?![A-Za-z])"
)
_OCR_NOISE_RUN = re.compile(r"[~^|\\`]{2,}|[?؟]{3,}")
_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)


@dataclass(frozen=True, slots=True)
class TextTransformation:
    """Traceable record of a single deterministic preprocessing rule."""

    page: int
    rule_id: str
    rule_version: str
    description: str
    occurrences: int


@dataclass(frozen=True, slots=True)
class DetectedArtifact:
    """Repeated header, footer, or page-number candidate flagged without deletion."""

    kind: str  # "repeated_header" | "repeated_footer" | "page_number"
    text: str
    normalized_text: str
    pages: tuple[int, ...]
    occurrence_count: int
    # Exact (page, normalized-line) locations of the artifact occurrences.
    # This lets the structural validator treat only real page-edge furniture as
    # excluded from legal structure without deleting the source text.
    positions: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class OcrFlag:
    """Suspected OCR irregularity on a specific page and line."""

    page: int
    line_number: int
    reason: str
    excerpt: str


@dataclass(frozen=True, slots=True)
class NormalizedLine:
    """A single line in normalized_text with explicit source-line provenance."""

    line_number: int
    text: str
    source_lines: tuple[int, ...]
    ocr_flags: tuple[OcrFlag, ...] = ()


@dataclass(frozen=True, slots=True)
class PreprocessedPage:
    """Page-level container preserving original, normalized, and matching text."""

    page_number: int
    original_text: str
    normalized_text: str
    matching_text: str
    char_start: int
    char_end: int
    transformations: tuple[TextTransformation, ...] = ()
    ocr_flags: tuple[OcrFlag, ...] = ()
    normalized_lines: tuple[NormalizedLine, ...] = ()


@dataclass(frozen=True, slots=True)
class PreprocessedDocument:
    """Full preprocessed document with full provenance and non-destructive flags."""

    source_file: str
    preprocessing_version: str
    original_text: str
    normalized_text: str
    matching_text: str
    pages: tuple[PreprocessedPage, ...]
    transformations: tuple[TextTransformation, ...] = field(default_factory=tuple)
    detected_artifacts: tuple[DetectedArtifact, ...] = field(default_factory=tuple)
    ocr_flags: tuple[OcrFlag, ...] = field(default_factory=tuple)


def split_pages(content: str) -> list[tuple[int, str]]:
    """Split extracted content into (page_number, text) pairs using [[PDF_PAGE:N]]."""
    matches = list(_PAGE_MARKER.finditer(content))
    if not matches:
        return [(1, content)]

    pages: list[tuple[int, str]] = []
    leading = content[: matches[0].start()].strip()
    if leading:
        pages.append((1, leading))

    for index, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        page_text = content[start:end].strip("\r\n")
        pages.append((page_num, page_text))
    return pages


def normalize_digits(text: str) -> str:
    """Convert Arabic-Indic and Eastern Arabic digits to Western ASCII digits."""
    return text.translate(_DIGIT_TRANSLATION)


def _is_structural_or_list_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    return bool(
        _MARKDOWN_OR_HEADING_LINE.match(stripped)
        or _NUMBER_FIRST_HEADING_LINE.match(stripped)
        or _STANDALONE_PAGE_NUMBER.match(stripped)
    )


def _is_likely_unpunctuated_subheading(line: str) -> bool:
    """Conservative check to avoid merging short unpunctuated subheadings."""
    stripped = line.strip()
    return (
        bool(stripped)
        and len(stripped) < _MIN_WRAP_LINE_CHARS
        and not stripped.endswith(_TERMINAL_PUNCTUATION)
    )


def _can_join_wrap(
    tail_line: str,
    next_line: str,
) -> bool:
    """Return True only when tail_line -> next_line is a conservative soft wrap."""
    tail_stripped = tail_line.strip()
    next_stripped = next_line.strip()
    if not tail_stripped or not next_stripped:
        return False
    if _is_structural_or_list_line(tail_line) or _is_structural_or_list_line(next_line):
        return False
    if tail_stripped.endswith(_TERMINAL_PUNCTUATION):
        return False
    # Protect short unpunctuated subheadings whether on the current or next line.
    if len(tail_stripped) < _MIN_WRAP_LINE_CHARS:
        return False
    if _is_likely_unpunctuated_subheading(next_line):
        return False
    return True


def _rejoin_soft_wraps(
    lines: list[tuple[str, tuple[int, ...]]],
) -> tuple[list[tuple[str, tuple[int, ...]]], int]:
    """Conservatively rejoin 2+ soft-wrapped prose lines while preserving provenance."""
    if len(lines) < 2:
        return lines, 0

    merged: list[tuple[str, tuple[int, ...]]] = []
    joins = 0
    idx = 0
    while idx < len(lines):
        current_text, current_sources = lines[idx]
        tail_text = current_text
        sources = list(current_sources)
        joined_text = current_text

        while idx + 1 < len(lines):
            next_text, next_sources = lines[idx + 1]
            if not _can_join_wrap(tail_text, next_text):
                break
            joined_text = f"{joined_text.rstrip()} {next_text.lstrip()}"
            sources.extend(next_sources)
            tail_text = next_text
            joins += 1
            idx += 1

        merged.append((joined_text, tuple(sources)))
        idx += 1
    return merged, joins


def _collapse_blank_lines_with_provenance(
    lines: list[tuple[str, tuple[int, ...]]],
) -> tuple[list[tuple[str, tuple[int, ...]]], int]:
    """Collapse 3+ consecutive newlines (2+ blank lines) to 1 blank line and strip edges."""
    result: list[tuple[str, tuple[int, ...]]] = []
    collapsed_runs = 0
    blank_run = 0
    for text, sources in lines:
        if not text:
            blank_run += 1
            if blank_run == 1:
                result.append((text, sources))
            elif blank_run == 2:
                collapsed_runs += 1
        else:
            blank_run = 0
            result.append((text, sources))

    while result and not result[0][0]:
        result.pop(0)
    while result and not result[-1][0]:
        result.pop()
    return result, collapsed_runs


def _normalize_page_text(
    page_number: int,
    raw_text: str,
    *,
    rejoin_line_wraps: bool = True,
) -> tuple[str, list[tuple[str, tuple[int, ...]]], list[TextTransformation]]:
    """Apply conservative, traceable normalization to a single page with line provenance."""
    transforms: list[TextTransformation] = []
    text = raw_text

    crlf_count = text.count("\r\n") + text.count("\r")
    if crlf_count:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        transforms.append(
            TextTransformation(
                page=page_number,
                rule_id="normalize_line_endings",
                rule_version=PREPROCESSING_VERSION,
                description="Normalize CRLF/CR line endings to LF",
                occurrences=crlf_count,
            )
        )

    raw_lines = text.split("\n")
    space_changes = 0
    tracked_lines: list[tuple[str, tuple[int, ...]]] = []
    for orig_line_no, line in enumerate(raw_lines, start=1):
        collapsed = _HORIZONTAL_SPACES.sub(" ", line).rstrip()
        if collapsed != line:
            space_changes += 1
        tracked_lines.append((collapsed, (orig_line_no,)))

    if space_changes:
        transforms.append(
            TextTransformation(
                page=page_number,
                rule_id="normalize_horizontal_whitespace",
                rule_version=PREPROCESSING_VERSION,
                description="Collapse runs of spaces/tabs and trim trailing whitespace",
                occurrences=space_changes,
            )
        )

    if rejoin_line_wraps:
        tracked_lines, wrap_joins = _rejoin_soft_wraps(tracked_lines)
        if wrap_joins:
            transforms.append(
                TextTransformation(
                    page=page_number,
                    rule_id="rejoin_soft_wrapped_lines",
                    rule_version=PREPROCESSING_VERSION,
                    description="Conservatively rejoin soft-wrapped prose lines",
                    occurrences=wrap_joins,
                )
            )

    tracked_lines, blank_runs = _collapse_blank_lines_with_provenance(tracked_lines)
    if blank_runs:
        transforms.append(
            TextTransformation(
                page=page_number,
                rule_id="collapse_excess_blank_lines",
                rule_version=PREPROCESSING_VERSION,
                description="Collapse 3+ consecutive newlines to 2",
                occurrences=blank_runs,
            )
        )

    rebuilt = "\n".join(item[0] for item in tracked_lines)
    return rebuilt, tracked_lines, transforms


def _build_matching_text(normalized_text: str) -> str:
    """Create a line-aligned matching representation with normalized digits & Arabic."""
    return "\n".join(
        normalize_arabic(line) if line.strip() else ""
        for line in normalized_text.split("\n")
    )


def _detect_ocr_flags(page_number: int, original_text: str) -> list[OcrFlag]:
    """Flag suspected OCR issues without modifying the source text."""
    flags: list[OcrFlag] = []
    # Use the exact same line-splitting convention as _normalize_page_text.
    lines = original_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        reasons: list[str] = []
        if _OCR_REPLACEMENT_CHAR.search(stripped):
            reasons.append("replacement_character")
        if _OCR_SPACED_ARABIC.search(stripped):
            reasons.append("spaced_arabic_letters")
        if _OCR_MIXED_TOKEN.search(
            _ARABIC_PROCLITIC_ROMAN_NUMERAL.sub(" ", stripped)
        ):
            reasons.append("mixed_arabic_latin_token")
        if _OCR_NOISE_RUN.search(stripped):
            reasons.append("unusual_punctuation_run")
        if reasons:
            flags.append(
                OcrFlag(
                    page=page_number,
                    line_number=line_no,
                    reason=",".join(reasons),
                    excerpt=stripped[:120],
                )
            )
    return flags


# Running headers that look like legal headings are still page furniture when
# they recur at the top of a page. Requiring a third occurrence keeps a genuine
# one-off section heading from being mistaken for a running header.
_HEADING_LIKE_ARTIFACT_MIN_OCCURRENCES = 3
_EDGE_LINES_PER_SIDE = 2
_MAX_ARTIFACT_LINE_CHARS = 140


def _detect_repeated_artifacts(
    pages: list[PreprocessedPage],
    *,
    min_occurrences: int | None = None,
) -> list[DetectedArtifact]:
    """Detect repeated page-edge lines (headers/footers) and page numbers.

    Heading-shaped lines are included: Moroccan legal PDFs commonly repeat the
    current section title as a running header, and those lines must not become
    new hierarchy boundaries. The original page text is never modified.
    """
    if not pages:
        return []

    threshold = min_occurrences if min_occurrences is not None else (2 if len(pages) >= 2 else 99)
    header_buckets: dict[str, list[tuple[int, int, str]]] = {}
    footer_buckets: dict[str, list[tuple[int, int, str]]] = {}
    page_num_positions: list[tuple[int, int, str]] = []

    for page in pages:
        numbered_lines = [
            (line_number, raw.strip())
            for line_number, raw in enumerate(page.normalized_text.splitlines(), start=1)
            if raw.strip()
        ]
        if not numbered_lines:
            continue

        header_positions = {line_number for line_number, _ in numbered_lines[:_EDGE_LINES_PER_SIDE]}
        footer_positions = {
            line_number for line_number, _ in numbered_lines[-_EDGE_LINES_PER_SIDE:]
        }
        seen_positions: set[int] = set()
        for line_number, line in numbered_lines[:_EDGE_LINES_PER_SIDE] + numbered_lines[-_EDGE_LINES_PER_SIDE:]:
            if line_number in seen_positions:
                continue
            seen_positions.add(line_number)
            if _STANDALONE_PAGE_NUMBER.match(line):
                page_num_positions.append((page.page_number, line_number, line))
                continue
            if len(line) > _MAX_ARTIFACT_LINE_CHARS:
                continue
            key = normalize_arabic(line)
            if not key:
                continue
            if line_number in header_positions:
                header_buckets.setdefault(key, []).append((page.page_number, line_number, line))
            if line_number in footer_positions:
                footer_buckets.setdefault(key, []).append((page.page_number, line_number, line))

    artifacts: list[DetectedArtifact] = []

    def _append_repeated(
        kind: str,
        buckets: dict[str, list[tuple[int, int, str]]],
    ) -> None:
        for key, hits in sorted(buckets.items()):
            unique_hits = list(dict.fromkeys((page, line) for page, line, _ in hits))
            required = threshold
            if (
                min_occurrences is None
                and _MARKDOWN_OR_HEADING_LINE.match(hits[0][2])
            ):
                required = max(required, _HEADING_LIKE_ARTIFACT_MIN_OCCURRENCES)
            if len(unique_hits) < required:
                continue
            artifacts.append(
                DetectedArtifact(
                    kind=kind,
                    text=hits[0][2],
                    normalized_text=key,
                    pages=tuple(page for page, _ in unique_hits),
                    occurrence_count=len(unique_hits),
                    positions=tuple(unique_hits),
                )
            )

    _append_repeated("repeated_header", header_buckets)
    _append_repeated("repeated_footer", footer_buckets)

    unique_page_numbers = list(
        dict.fromkeys((page, line) for page, line, _ in page_num_positions)
    )
    if unique_page_numbers:
        artifacts.append(
            DetectedArtifact(
                kind="page_number",
                text=page_num_positions[0][2],
                normalized_text=normalize_digits(page_num_positions[0][2]),
                pages=tuple(sorted({page for page, _ in unique_page_numbers})),
                occurrence_count=len(unique_page_numbers),
                positions=tuple(unique_page_numbers),
            )
        )
    return artifacts


def preprocess_document(
    content: str,
    *,
    source_file: str = "unknown.pdf",
    rejoin_line_wraps: bool = True,
    min_artifact_occurrences: int | None = None,
) -> PreprocessedDocument:
    """Run conservative, deterministic preprocessing over page-marked document text."""
    raw_pages = split_pages(content)
    preprocessed_pages: list[PreprocessedPage] = []
    all_transforms: list[TextTransformation] = []
    all_ocr_flags: list[OcrFlag] = []

    cursor = 0
    for page_num, page_raw in raw_pages:
        norm_text, tracked_lines, page_transforms = _normalize_page_text(
            page_num,
            page_raw,
            rejoin_line_wraps=rejoin_line_wraps,
        )
        match_text = _build_matching_text(norm_text)
        ocr_flags = _detect_ocr_flags(page_num, page_raw)
        ocr_by_orig_line: dict[int, list[OcrFlag]] = {}
        for flag in ocr_flags:
            ocr_by_orig_line.setdefault(flag.line_number, []).append(flag)

        normalized_lines = tuple(
            NormalizedLine(
                line_number=norm_line_no,
                text=line_text,
                source_lines=src_lines,
                ocr_flags=tuple(
                    flag
                    for src_ln in src_lines
                    for flag in ocr_by_orig_line.get(src_ln, ())
                ),
            )
            for norm_line_no, (line_text, src_lines) in enumerate(tracked_lines, start=1)
        )

        char_start = cursor
        char_end = char_start + len(norm_text)
        cursor = char_end + 2  # accounts for "\n\n" page joiner

        preprocessed_pages.append(
            PreprocessedPage(
                page_number=page_num,
                original_text=page_raw,
                normalized_text=norm_text,
                matching_text=match_text,
                char_start=char_start,
                char_end=char_end,
                transformations=tuple(page_transforms),
                ocr_flags=tuple(ocr_flags),
                normalized_lines=normalized_lines,
            )
        )
        all_transforms.extend(page_transforms)
        all_ocr_flags.extend(ocr_flags)

    artifacts = _detect_repeated_artifacts(
        preprocessed_pages,
        min_occurrences=min_artifact_occurrences,
    )
    full_normalized = "\n\n".join(p.normalized_text for p in preprocessed_pages)
    full_matching = "\n\n".join(p.matching_text for p in preprocessed_pages)

    return PreprocessedDocument(
        source_file=source_file,
        preprocessing_version=PREPROCESSING_VERSION,
        original_text=content,
        normalized_text=full_normalized,
        matching_text=full_matching,
        pages=tuple(preprocessed_pages),
        transformations=tuple(all_transforms),
        detected_artifacts=tuple(artifacts),
        ocr_flags=tuple(all_ocr_flags),
    )
