"""Local PyMuPDF PDF extraction with a backend-independent canonical schema.

This module is read-only with respect to project ingestion. It never calls Azure,
OCR, or cloud services. Native text and geometry are preserved; no legal semantics
are inferred here.
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Literal

import fitz
from pydantic import BaseModel, Field


ExtractionMethod = Literal["pymupdf-native", "qalam-native"]


class ExtractedBlock(BaseModel):
    block_id: str
    page_number: int
    text: str
    block_type: str
    bbox: tuple[float, float, float, float]
    font_size: float | None = None
    font_name: str | None = None
    source_start: int
    source_end: int
    reading_order: int
    extraction_method: ExtractionMethod = "pymupdf-native"
    confidence: float | None = None
    flags: tuple[str, ...] = ()


class ExtractedPage(BaseModel):
    page_number: int
    width: float
    height: float
    text: str
    source_start: int
    source_end: int
    blocks: list[ExtractedBlock]
    native_text_chars: int
    extraction_method: ExtractionMethod = "pymupdf-native"


class CanonicalPdfDocument(BaseModel):
    source_file: str
    pdf_path: str
    pdf_sha256: str
    page_count: int
    text: str
    pages: list[ExtractedPage]
    extraction_method: ExtractionMethod = "pymupdf-native"
    warnings: list[str] = Field(default_factory=list)


def _stable_block_id(source_file: str, page_number: int, reading_order: int) -> str:
    key = f"{source_file}|{page_number}|{reading_order}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def extract_pdf_with_pymupdf(pdf_path: str | Path, *, source_file: str | None = None) -> CanonicalPdfDocument:
    """Extract native PDF text and geometry without semantic correction."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(path)

    resolved_source = source_file or path.name
    pdf_bytes = path.read_bytes()
    digest = hashlib.sha256(pdf_bytes).hexdigest()

    doc = fitz.open(str(path))
    pages: list[ExtractedPage] = []
    full_parts: list[str] = []
    global_offset = 0
    warnings: list[str] = []

    for page_number in range(1, len(doc) + 1):
        page = doc[page_number - 1]
        marker = f"[[PDF_PAGE:{page_number}]]"
        marker_start = global_offset
        full_parts.append(marker)
        global_offset += len(marker)
        full_parts.append("\n")
        global_offset += 1

        page_text_parts: list[str] = []
        blocks: list[ExtractedBlock] = []
        page_dict = page.get_text("dict")

        for reading_order, block in enumerate(page_dict.get("blocks", ())):
            if block.get("type") != 0:
                continue

            line_texts: list[str] = []
            font_names: list[str] = []
            font_sizes: list[float] = []
            for line in block.get("lines", ()):
                span_parts: list[str] = []
                for span in line.get("spans", ()):
                    span_text = span.get("text", "")
                    if span_text:
                        span_parts.append(span_text)
                        if span.get("font"):
                            font_names.append(str(span["font"]))
                        if isinstance(span.get("size"), (int, float)):
                            font_sizes.append(float(span["size"]))
                if span_parts:
                    line_texts.append("".join(span_parts).strip())

            text = "\n".join(line for line in line_texts if line).strip()
            if not text:
                continue

            source_start = global_offset
            page_text_parts.append(text)
            full_parts.append(text)
            global_offset += len(text)
            source_end = global_offset

            if page_text_parts:
                full_parts.append("\n")
                global_offset += 1

            bbox = block.get("bbox")
            bbox_tuple = (
                float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            ) if bbox and len(bbox) == 4 else (0.0, 0.0, 0.0, 0.0)

            flags: tuple[str, ...] = ()
            if len(text.strip()) < 2:
                flags += ("very_short",)

            blocks.append(ExtractedBlock(
                block_id=_stable_block_id(resolved_source, page_number, reading_order),
                page_number=page_number,
                text=text,
                block_type="text",
                bbox=bbox_tuple,
                font_size=max(font_sizes) if font_sizes else None,
                font_name=font_names[-1] if font_names else None,
                source_start=source_start,
                source_end=source_end,
                reading_order=reading_order,
                extraction_method="pymupdf-native",
                confidence=None,
                flags=flags,
            ))

        page_text = "\n".join(page_text_parts)
        page_source_start = marker_start
        page_source_end = global_offset

        if len(page_text) < 40:
            warnings.append(f"page {page_number}: low native text coverage ({len(page_text)} chars)")

        pages.append(ExtractedPage(
            page_number=page_number,
            width=float(page.rect.width),
            height=float(page.rect.height),
            text=page_text,
            source_start=page_source_start,
            source_end=page_source_end,
            blocks=blocks,
            native_text_chars=len(page_text),
            extraction_method="pymupdf-native",
        ))

        if page_number != len(doc):
            full_parts.append("\n")
            global_offset += 1

    doc.close()
    return CanonicalPdfDocument(
        source_file=resolved_source,
        pdf_path=str(path),
        pdf_sha256=digest,
        page_count=len(pages),
        text="".join(full_parts),
        pages=pages,
        extraction_method="pymupdf-native",
        warnings=warnings,
    )
