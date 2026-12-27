"""Recover article headings that Document Intelligence drops or displaces.

The PDF text layer is used only to locate missing article numbers and their
page position, and to split merged article headings. Legal text always comes
from Document Intelligence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from src.arabic_text import normalize_arabic, parse_article_heading
from src.ingestion.heading_numbers import normalize_numbered_headings

_PAGE_MARKER = re.compile(r"\[\[PDF_PAGE:(\d+)\]\]")
_MARKDOWN_HEADING = re.compile(r"^\s*#{1,6}\s")
_MARKDOWN_PREFIX = re.compile(r"^\s*#{1,6}\s*")
_TABLE_HEADING = re.compile(
    r"^\s*<td>\s*(المادة\s*[0-9]{1,4}(?:[-–][0-9]{1,3})?)\s*</td>\s*$"
)
_TRAILING_HEADING = re.compile(
    r"(المادة\s*[0-9]{1,4}(?:[-–][0-9]{1,3})?)\s*$"
)
_EMBEDDED_HEADING = re.compile(r"المادة\s*[0-9]{1,4}(?:[-–][0-9]{1,3})?")
_STRUCTURE_HEADING = re.compile(
    r"^(?:الكتاب|الباب|القسم|الفرع|التمهيد|المقدمة)(?=\s|$)"
)
_ARTICLE_VALUE = re.compile(r"[0-9]{1,4}(?:-[0-9]{1,3})?")
_TRAILING_PUNCTUATION = " \t:.-–—؛،"


def _valid_identifier(value: str) -> bool:
    if not _ARTICLE_VALUE.fullmatch(value):
        return False
    base_text, _, suffix_text = value.partition("-")
    base = int(base_text)
    if not 1 <= base <= 1000:
        return False
    if not suffix_text:
        return True
    if not suffix_text.isdigit():
        return False
    return 1 <= int(suffix_text) <= 30 and int(suffix_text) < base


@dataclass(frozen=True, slots=True)
class _HeadingPosition:
    page: int
    line: int
    total_lines: int

    @property
    def ratio(self) -> float:
        return self.line / max(1, self.total_lines)


def _article_value(heading: str) -> str | None:
    parsed = parse_article_heading(heading)
    if parsed is None:
        return None
    value = parsed.value.split()[0]
    return value if _valid_identifier(value) else None


def _heading_numbers(content: str) -> set[str]:
    numbers: set[str] = set()
    for line in content.splitlines():
        value = _article_value(_PAGE_MARKER.sub("", line))
        if value is not None:
            numbers.add(value)
    return numbers


def _exact_heading_value(line: str) -> str | None:
    parsed = parse_article_heading(line)
    if parsed is None:
        return None
    value = parsed.value.split()[0]
    if not _valid_identifier(value):
        return None
    normalized = re.sub(r"^[\s#>*_\-]+", "", normalize_arabic(line))
    expected = normalize_arabic(parsed.normalized_number)
    compact = normalized.replace(" ", "")
    expected_compact = expected.replace(" ", "")
    if not compact.startswith(expected_compact):
        return None
    if compact[len(expected_compact) :].strip(_TRAILING_PUNCTUATION):
        return None
    return value


def _pdf_heading_positions(
    pdf_path: Path,
) -> tuple[dict[str, list[_HeadingPosition]], int]:
    positions: dict[str, list[_HeadingPosition]] = {}
    reader = PdfReader(str(pdf_path))
    for page_number, page in enumerate(reader.pages, start=1):
        lines = (page.extract_text() or "").splitlines()
        for line_number, line in enumerate(lines):
            value = _exact_heading_value(line)
            if value is None:
                continue
            positions.setdefault(value, []).append(
                _HeadingPosition(
                    page=page_number,
                    line=line_number,
                    total_lines=len(lines),
                )
            )
    return positions, len(reader.pages)


def _line_has_body(line: str) -> bool:
    parsed = parse_article_heading(_PAGE_MARKER.sub("", line))
    if parsed is None:
        return False
    normalized = _MARKDOWN_PREFIX.sub("", normalize_arabic(line))
    return len(normalized) > len(normalize_arabic(parsed.normalized_number)) + 2


def _is_next_value(current: str | None, value: str) -> bool:
    if current is None:
        return True
    if "-" in current or "-" in value:
        return False
    return value.isdigit() and int(value) == int(current) + 1


def _split_embedded_heading(
    raw_line: str,
    missing: set[str],
) -> list[str] | None:
    if not _MARKDOWN_HEADING.match(raw_line):
        return None
    body = _MARKDOWN_PREFIX.sub("", raw_line.strip())
    match = _EMBEDDED_HEADING.search(body)
    if not match or match.start() == 0:
        return None
    prefix = body[: match.start()].strip()
    if not _STRUCTURE_HEADING.match(normalize_arabic(prefix)):
        return None
    parsed = parse_article_heading(body[match.start() :])
    if parsed is None:
        return None
    value = parsed.value.split()[0]
    if value not in missing:
        return None
    remainder = body[match.end() :].strip()
    lines = ["", prefix, "", match.group(0)]
    if remainder:
        lines.extend(["", remainder])
    lines.append("")
    return lines


def _repair_displaced_headings(content: str, missing: set[str]) -> str:
    """Split markdown heading lines that contain a merged article heading."""
    output: list[str] = []
    current_number: str | None = None
    current_has_body = False

    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if _PAGE_MARKER.fullmatch(stripped):
            output.append(raw_line)
            continue

        embedded = _split_embedded_heading(raw_line, missing)
        if embedded is not None:
            output.extend(embedded)
            value = _article_value(embedded[3])
            current_number = value
            current_has_body = len(embedded) > 5
            continue

        if _MARKDOWN_HEADING.match(raw_line):
            match = _TRAILING_HEADING.search(stripped)
            if match:
                heading_text = match.group(1)
                number = _article_value(heading_text)
                prefix = _MARKDOWN_PREFIX.sub("", stripped[: match.start()]).strip()
                if (
                    number is not None
                    and number in missing
                    and prefix
                    and _is_next_value(current_number, number)
                ):
                    if _STRUCTURE_HEADING.match(normalize_arabic(prefix)):
                        output.extend(["", prefix, "", heading_text, ""])
                        current_number = number
                        current_has_body = False
                        continue
                    if current_number is not None and not current_has_body:
                        output.extend(["", prefix, "", heading_text, ""])
                        current_number = number
                        current_has_body = False
                        continue
                    output.extend(["", heading_text, "", prefix, ""])
                    current_number = number
                    current_has_body = True
                    continue

        output.append(raw_line)
        value = _article_value(_PAGE_MARKER.sub("", raw_line))
        if value is not None:
            current_number = value
            current_has_body = _line_has_body(raw_line)
        elif stripped and _STRUCTURE_HEADING.match(
            normalize_arabic(_MARKDOWN_PREFIX.sub("", stripped))
        ):
            current_number = None
            current_has_body = False
        elif stripped and current_number is not None:
            current_has_body = True

    return "\n".join(output)


def _repair_table_headings(content: str, missing: set[str]) -> str:
    output: list[str] = []
    for raw_line in content.splitlines():
        match = _TABLE_HEADING.match(raw_line)
        if match:
            number = _article_value(match.group(1))
            if number is not None and number in missing:
                output.extend(["", match.group(1), ""])
                continue
        output.append(raw_line)
    return "\n".join(output)


def _sort_key(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in value.split("-") if part.isdigit())


def _insert_page_headings(
    content: str,
    positions: dict[str, list[_HeadingPosition]],
    missing: set[str],
    page_count: int,
) -> str:
    insertions: dict[int, list[str]] = {}
    append_at_end: list[str] = []

    for number in sorted(missing, key=_sort_key):
        candidates = positions.get(number)
        if not candidates:
            continue
        top = [item for item in candidates if item.ratio <= 0.15]
        bottom = [item for item in candidates if item.ratio >= 0.85]
        if top:
            page = top[0].page
        elif bottom:
            page = bottom[0].page + 1
            if page > page_count:
                append_at_end.append(number)
                continue
        else:
            continue
        insertions.setdefault(page, []).append(number)

    for page, numbers in insertions.items():
        marker = f"[[PDF_PAGE:{page}]]"
        marker_index = content.find(marker)
        if marker_index < 0:
            continue
        block = "\n\n".join(
            f"المادة {number}" for number in sorted(numbers, key=_sort_key)
        )
        insertion_point = marker_index + len(marker)
        content = (
            content[:insertion_point]
            + f"\n\n{block}\n\n"
            + content[insertion_point:].lstrip("\n")
        )

    if append_at_end:
        block = "\n\n".join(
            f"المادة {number}" for number in sorted(append_at_end, key=_sort_key)
        )
        content = f"{content.rstrip()}\n\n{block}\n"
    return content


def repair_article_headings(content: str, pdf_path: Path) -> str:
    """Repair missing or displaced article headings using the PDF text layer."""
    content = normalize_numbered_headings(content)
    positions, page_count = _pdf_heading_positions(pdf_path)
    missing = set(positions) - _heading_numbers(content)
    content = _repair_displaced_headings(content, missing)

    missing = set(positions) - _heading_numbers(content)
    content = _repair_table_headings(content, missing)

    missing = set(positions) - _heading_numbers(content)
    return _insert_page_headings(content, positions, missing, page_count)
