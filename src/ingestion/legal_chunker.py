"""Structure-aware Arabic legal chunking by article number."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Any

from src.arabic_text import (
    ArticleHeading,
    normalize_arabic,
    parse_article_heading,
)
from src.catalog import LawInfo

_STRUCTURE_HEADING = re.compile(
    r"^(?:الكتاب|الباب|القسم|الفرع|الفصل|التمهيد|المقدمة)(?=\s|$)"
)
_MARKDOWN_PREFIX = re.compile(r"^\s*#{1,6}\s*")
_WHITESPACE = re.compile(r"\s+")
_TOC_LINE = re.compile(
    r"(?:\.{4,}|…{3,}|_{4,})\s*[0-9\u0660-\u0669\u06f0-\u06f9]{1,4}\s*$",
    re.MULTILINE,
)
_PAGE_MARKER = re.compile(r"\[\[PDF_PAGE:(\d+)\]\]")

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LegalChunk:
    text: str
    law_name_ar: str
    law_name_fr: str | None
    article_number: str
    chapter: str | None
    source_file: str
    chunk_part: int
    chunk_total: int
    pages: tuple[int, ...] = ()
    language: str = "ar"
    is_official_source: bool = True

    @property
    def page_start(self) -> int | None:
        return min(self.pages) if self.pages else None

    @property
    def page_end(self) -> int | None:
        return max(self.pages) if self.pages else None

    def to_payload(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "law_name_ar": self.law_name_ar,
            "law_name_fr": self.law_name_fr,
            "article_number": self.article_number,
            "chapter": self.chapter,
            "language": self.language,
            "is_official_source": self.is_official_source,
            "source_file": self.source_file,
            "chunk_part": self.chunk_part,
            "chunk_total": self.chunk_total,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "pages": list(self.pages),
        }


@dataclass(slots=True)
class _ArticleDraft:
    heading: ArticleHeading
    chapter: str | None
    lines: list[str]
    pages: set[int]


def _clean_line(line: str) -> str:
    return _MARKDOWN_PREFIX.sub("", line).strip()


def _is_structure_heading(line: str) -> bool:
    normalized = normalize_arabic(line)
    normalized = re.sub(r"^[\s#>*_\-]+", "", normalized)
    if normalized.startswith("الفصل") and not any(
        separator in normalized for separator in (":", "：")
    ):
        # In the commercial code, "الفصل" labels sections (e.g. "الفصل
        # الثالث: آثار التقييدات"), while articles use "المادة". A bare
        # "الفصل 3" could still be an article in other laws, so require the
        # colon before treating it as structure.
        return False
    return (
        len(normalized) <= 180
        and not normalized.endswith((".", "؛"))
        and bool(_STRUCTURE_HEADING.match(normalized))
    )


def _looks_like_toc(text: str) -> bool:
    return len(text) < 800 and bool(_TOC_LINE.search(text))


def _split_text(text: str, max_chars: int) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    parts: list[str] = []
    while len(text) > max_chars:
        cut = text.rfind("\n", max_chars // 2, max_chars)
        if cut <= 0:
            cut = text.rfind(" ", max_chars // 2, max_chars)
        if cut <= 0:
            cut = max_chars
        part = text[:cut].strip()
        if part:
            parts.append(part)
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def _flush_article(
    draft: _ArticleDraft,
    law: LawInfo,
    source_file: str,
    *,
    max_chars: int,
    min_chars: int,
) -> list[LegalChunk]:
    text = "\n".join(draft.lines).strip()
    canonical_heading = draft.heading.normalized_number
    if not text.startswith(canonical_heading):
        text = f"{canonical_heading}\n{text}"

    if len(normalize_arabic(text)) < min_chars or _looks_like_toc(text):
        return []

    parts = _split_text(text, max_chars)
    chunks: list[LegalChunk] = []
    for index, part in enumerate(parts, start=1):
        if not part.startswith(canonical_heading):
            part = f"{canonical_heading}\n{part}"
        chunks.append(
            LegalChunk(
                text=part,
                law_name_ar=law.law_name_ar,
                law_name_fr=law.law_name_fr,
                article_number=canonical_heading,
                chapter=draft.chapter,
                source_file=source_file,
                chunk_part=index,
                chunk_total=len(parts),
                pages=tuple(sorted(draft.pages)),
            )
        )
    return chunks


def chunk_document(
    content: str,
    law: LawInfo,
    source_file: str,
    *,
    max_chars: int = 1600,
    min_chars: int = 30,
) -> list[LegalChunk]:
    """Split DI markdown into article-aware chunks with legal metadata."""
    chapter: str | None = None
    current: _ArticleDraft | None = None
    current_page: int | None = None
    chunks: list[LegalChunk] = []

    for raw_line in content.splitlines():
        line = _clean_line(raw_line)
        page_matches = _PAGE_MARKER.findall(line)
        if page_matches:
            current_page = int(page_matches[-1])
            line = _PAGE_MARKER.sub("", line).strip()
            if not line:
                continue

        if _is_structure_heading(line):
            if current is not None:
                chunks.extend(
                    _flush_article(
                        current,
                        law,
                        source_file,
                        max_chars=max_chars,
                        min_chars=min_chars,
                    )
                )
                current = None
            chapter = _WHITESPACE.sub(" ", line)[:200]
            continue

        heading = parse_article_heading(line)
        if heading is not None:
            if current is not None:
                chunks.extend(
                    _flush_article(
                        current,
                        law,
                        source_file,
                        max_chars=max_chars,
                        min_chars=min_chars,
                    )
                )
            current = _ArticleDraft(
                heading=heading,
                chapter=chapter,
                lines=[line],
                pages={current_page} if current_page is not None else set(),
            )
            continue

        if current is not None:
            current.lines.append(line)
            if current_page is not None:
                current.pages.add(current_page)

    if current is not None:
        chunks.extend(
            _flush_article(
                current,
                law,
                source_file,
                max_chars=max_chars,
                min_chars=min_chars,
            )
        )

    deduplicated: list[LegalChunk] = []
    seen: set[tuple[str, str, str | None, int, str]] = set()
    for chunk in chunks:
        fingerprint = hashlib.sha1(
            normalize_arabic(chunk.text).encode("utf-8")
        ).hexdigest()
        key = (
            chunk.law_name_ar,
            chunk.article_number,
            chunk.chapter,
            chunk.chunk_part,
            fingerprint,
        )
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(chunk)

    unique: list[LegalChunk] = []
    seen_articles: set[str] = set()
    previous_article: str | None = None
    keep_previous_group = False
    for chunk in deduplicated:
        if chunk.article_number != previous_article:
            previous_article = chunk.article_number
            keep_previous_group = chunk.article_number not in seen_articles
            if keep_previous_group:
                seen_articles.add(chunk.article_number)
            else:
                logger.warning(
                    "Dropping repeated article %s from chapter %r "
                    "(first occurrence kept).",
                    chunk.article_number,
                    chunk.chapter,
                )
        if keep_previous_group:
            unique.append(chunk)
    return unique
