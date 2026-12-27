"""Qalam-backed PDF extraction adapter.

Converts Qalam's native page/block/line/table/image output into the existing
canonical Pydantic extraction models. No legal rewriting or OCR is introduced.
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

try:
    import qalam
except ImportError as exc:
    qalam = None

from src.ingestion.local_pdf_extractor import (
    CanonicalPdfDocument,
    ExtractedBlock,
    ExtractedPage,
)


def _stable_block_id(source_file: str, page_number: int, reading_order: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_file}|qalam|{page_number}|{reading_order}"))


def _block_type(block: object) -> str:
    kind = getattr(block, "kind", None)
    if kind:
        return str(kind)
    name = type(block).__name__.lower()
    if "table" in name:
        return "table"
    if "image" in name:
        return "image"
    return "text"


def extract_pdf_with_qalam(pdf_path: str | Path, *, source_file: str | None = None) -> CanonicalPdfDocument:
    """Extract a PDF through the official Qalam Document API."""
    if qalam is None:
        raise RuntimeError("Qalam is not installed. Install qalam==0.1.3.")

    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(path)

    resolved_source = source_file or path.name
    pdf_bytes = path.read_bytes()
    digest = hashlib.sha256(pdf_bytes).hexdigest()

    document = qalam.Document(str(path))
    pages: list[ExtractedPage] = []
    full_parts: list[str] = []
    global_offset = 0
    warnings: list[str] = []

    for page in document.pages:
        page_number = int(page.number)
        marker = f"[[PDF_PAGE:{page_number}]]"
        marker_start = global_offset
        full_parts.append(marker)
        global_offset += len(marker)
        full_parts.append("\n")
        global_offset += 1

        blocks: list[ExtractedBlock] = []
        page_text_parts: list[str] = []

        q_blocks = list(getattr(page, "blocks", ()) or ())
        for reading_order, block in enumerate(q_blocks):
            text = getattr(block, "text", "") or ""
            text = str(text).strip()
            block_kind = _block_type(block)

            source_start = global_offset
            if text:
                page_text_parts.append(text)
                full_parts.append(text)
                global_offset += len(text)
                source_end = global_offset
                full_parts.append("\n")
                global_offset += 1
            else:
                source_end = global_offset

            bbox = getattr(block, "bbox", None)
            bbox_tuple = (
                float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            ) if bbox is not None and len(bbox) == 4 else (0.0, 0.0, 0.0, 0.0)

            confidence = getattr(block, "confidence", None)
            if confidence is not None:
                try:
                    confidence = float(confidence)
                except (TypeError, ValueError):
                    confidence = None

            lines = getattr(block, "lines", ()) or ()
            font_name: str | None = None
            font_size: float | None = None
            for line in lines:
                line_font = getattr(line, "font", None)
                if line_font:
                    font_name = str(line_font)
                line_size = getattr(line, "size", None)
                if isinstance(line_size, (int, float)):
                    font_size = float(line_size)

            flags: tuple[str, ...] = ()
            if block_kind == "image":
                flags += ("image_block",)
                unsupported = getattr(block, "unsupported_reason", None)
                if unsupported:
                    flags += ("unsupported_image:" + str(unsupported),)

            blocks.append(ExtractedBlock(
                block_id=_stable_block_id(resolved_source, page_number, reading_order),
                page_number=page_number,
                text=text,
                block_type=block_kind,
                bbox=bbox_tuple,
                font_size=font_size,
                font_name=font_name,
                source_start=source_start,
                source_end=source_end,
                reading_order=int(getattr(block, "reading_index", reading_order) or reading_order),
                extraction_method="qalam-native",  # type: ignore[typeddict-item]
                confidence=confidence,
                flags=flags,
            ))

        page_text = "\n".join(page_text_parts)
        page_confidence = getattr(page, "confidence", None)
        needs_ocr = bool(getattr(page, "needs_ocr", False))
        if needs_ocr:
            warnings.append(
                f"page {page_number}: Qalam requires OCR fallback"
            )

        reasons = getattr(page, "reasons", ()) or ()
        if reasons:
            warnings.append(
                f"page {page_number}: Qalam warnings: " + "; ".join(str(r) for r in reasons)
            )

        pages.append(ExtractedPage(
            page_number=page_number,
            width=float(getattr(page, "width", 0.0) or 0.0),
            height=float(getattr(page, "height", 0.0) or 0.0),
            text=page_text,
            source_start=marker_start,
            source_end=global_offset,
            blocks=blocks,
            native_text_chars=len(page_text),
            extraction_method="qalam-native",  # type: ignore[typeddict-item]
        ))

        if page_number != len(document.pages):
            full_parts.append("\n")
            global_offset += 1

    return CanonicalPdfDocument(
        source_file=resolved_source,
        pdf_path=str(path),
        pdf_sha256=digest,
        page_count=len(pages),
        text="".join(full_parts),
        pages=pages,
        extraction_method="qalam-native",  # type: ignore[typeddict-item]
        warnings=warnings,
    )
