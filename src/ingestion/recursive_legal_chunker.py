from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from pydantic import BaseModel

from src.catalog import resolve_law
from src.ingestion.legal_document_tree import LegalDocumentTree, LegalTreeNode

CHUNKER_VERSION = "1.0.0"

_LAYOUT_CONTROLS = r"\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069"
_LIST_LINE_RE = re.compile(
    rf"^\s*(?:[-*•]|[0-9]+[{_LAYOUT_CONTROLS}]*[.)-]|[أ-ي][{_LAYOUT_CONTROLS}]*[.)-])"
    rf"(?:[ \t]|[{_LAYOUT_CONTROLS}])+"
)


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    max_chars: int = 1600
    overlap_chars: int = 0


class LegalChunk(BaseModel):
    chunk_id: str
    source_file: str
    source_pdf_sha256: str
    text: str
    article_number: str | None
    parent_hierarchy: tuple[str, ...]
    document_id: str
    law_name_ar: str
    law_name_fr: str | None
    chapter: str | None
    chunk_part: int
    chunk_total: int
    provision_scope: str
    amending_law: str | None
    amending_article: str | None
    target_law: str | None
    target_article: str | None
    page_start: int
    page_end: int
    source_start: int | None
    source_end: int | None
    pages: tuple[int, ...]
    language: str = "ar"
    is_official_source: bool = True
    parent_node_id: str
    chunk_method: str


def _split_paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _split_list_items(text: str) -> list[str]:
    lines = text.splitlines()
    parts: list[str] = []
    current: list[str] = []
    for line in lines:
        if _LIST_LINE_RE.match(line) and current:
            parts.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        parts.append("\n".join(current).strip())
    return [p for p in parts if p]


def _split_sentences(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentence_re = re.compile(r"(?<=[.;؟!])\s+")
    pieces = sentence_re.split(text)
    parts: list[str] = []
    current = ""
    for piece in pieces:
        if len(current) + len(piece) + 1 <= max_chars:
            current = (current + " " + piece).strip()
        else:
            if current:
                parts.append(current)
            current = piece
    if current:
        parts.append(current)
    return parts or [text]


def _recursive_split(text: str, config: ChunkConfig) -> list[tuple[str, str]]:
    if len(text) <= config.max_chars:
        return [(text, "article_or_unit")]

    paragraphs = _split_paragraphs(text)
    if len(paragraphs) > 1:
        output: list[tuple[str, str]] = []
        for paragraph in paragraphs:
            if len(paragraph) <= config.max_chars:
                output.append((paragraph, "paragraph"))
            else:
                output.extend(_recursive_split(paragraph, config))
        return output

    list_parts = _split_list_items(text)
    if len(list_parts) > 1:
        output = []
        for part in list_parts:
            if len(part) <= config.max_chars:
                output.append((part, "list_item"))
            else:
                output.extend(_recursive_split(part, config))
        return output

    return [(piece, "sentence") for piece in _split_sentences(text, config.max_chars)]


def _hierarchy_for_node(tree: LegalDocumentTree, node: LegalTreeNode) -> tuple[str, ...]:
    by_id = {n.node_id: n for n in tree.nodes}
    labels: list[str] = []
    parent_id = node.parent_node_id
    seen: set[str] = set()
    while parent_id and parent_id not in seen:
        seen.add(parent_id)
        parent = by_id.get(parent_id)
        if parent is None:
            break
        if parent.node_type != "document_root":
            labels.append(parent.original_text)
        parent_id = parent.parent_node_id
    return tuple(reversed(labels))


_TERMINAL_PIECE_PUNCTUATION = (".", "؛", "!", "?", "؟", ":", "：")


def _descendant_text(tree: LegalDocumentTree, node: LegalTreeNode) -> tuple[str, int, int, int, int]:
    by_id = {n.node_id: n for n in tree.nodes}
    pieces: list[str] = []
    open_list_index: int | None = None
    page_start = node.page_start
    page_end = node.page_end
    source_start = node.source_start
    source_end = node.source_end

    def visit(parent_id: str) -> None:
        nonlocal page_start, page_end, source_start, source_end, open_list_index
        parent = by_id.get(parent_id)
        if parent is None:
            return
        for child_id in parent.child_node_ids:
            child = by_id.get(child_id)
            if child is None:
                continue
            if child.node_type in ("paragraph", "list_item"):
                text = child.original_text.strip()
                if text:
                    if child.node_type == "list_item":
                        pieces.append(text)
                        open_list_index = len(pieces) - 1
                    elif (
                        open_list_index is not None
                        and not pieces[open_list_index].rstrip().endswith(
                            _TERMINAL_PIECE_PUNCTUATION
                        )
                    ):
                        # A wrapped list item continues on the next extracted
                        # line. Keep the whole item in one chunk-sized unit.
                        pieces[open_list_index] = (
                            f"{pieces[open_list_index]} {text}"
                        )
                    else:
                        pieces.append(text)
                        open_list_index = None
                page_start = min(page_start, child.page_start)
                page_end = max(page_end, child.page_end)
                # Source offsets are page-relative, so min/max across pages is
                # meaningless. Keep the first (heading) start and the last
                # continuation end in document order instead.
                if child.source_start is not None:
                    if source_start is None:
                        source_start = child.source_start
                if child.source_end is not None:
                    source_end = child.source_end
            visit(child_id)

    visit(node.node_id)

    heading = node.original_text.strip()
    body = "\n\n".join(pieces)
    text = heading if not body else f"{heading}\n\n{body}".strip()
    return text, page_start, page_end, source_start if source_start is not None else 0, source_end if source_end is not None else 0


def chunk_legal_document_tree(tree: LegalDocumentTree, config: ChunkConfig | None = None) -> list[LegalChunk]:
    """Group article nodes with their paragraph/list descendants, then split only oversized units."""
    config = config or ChunkConfig()
    chunks: list[LegalChunk] = []

    article_nodes = [n for n in tree.nodes if n.node_type == "article_heading" and n.validation_status == "confirmed"]
    try:
        law = resolve_law(tree.source_file)
    except ValueError:
        law = None

    for node in article_nodes:
        text, page_start, page_end, source_start, source_end = _descendant_text(tree, node)
        hierarchy = _hierarchy_for_node(tree, node)
        if not text.strip():
            continue

        pieces = _recursive_split(text, config)
        for index, (piece, method) in enumerate(pieces, start=1):
            if config.overlap_chars and index > 1:
                previous = pieces[index - 2][0]
                overlap = previous[-config.overlap_chars:].strip()
                if overlap and not piece.startswith(overlap):
                    piece = overlap + "\n" + piece

            key = f"{tree.source_file}|{node.node_id}|{index}|{node.article_number or ''}|{node.provision_scope}|{piece}"
            chunks.append(LegalChunk(
                chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, key)),
                source_file=tree.source_file,
                source_pdf_sha256=tree.pdf_sha256,
                document_id=tree.pdf_sha256,
                law_name_ar=law.law_name_ar if law is not None else "",
                law_name_fr=law.law_name_fr if law is not None else None,
                chapter=hierarchy[-1] if hierarchy else None,
                chunk_part=index,
                chunk_total=len(pieces),
                text=piece,
                article_number=node.article_number,
                parent_hierarchy=hierarchy,
                provision_scope=node.provision_scope,
                amending_law=node.amending_law,
                amending_article=node.amending_article,
                target_law=node.target_law,
                target_article=node.target_article,
                page_start=page_start,
                page_end=page_end,
                source_start=source_start,
                source_end=source_end,
                pages=tuple(range(page_start, page_end + 1)),
                language="ar",
                is_official_source=True,
                parent_node_id=node.node_id,
                chunk_method=method,
            ))

    # Preserve confirmed non-article structural units that are not descendants of articles.
    article_ids = {n.node_id for n in article_nodes}
    descendant_ids: set[str] = set()
    by_id = {n.node_id: n for n in tree.nodes}

    def mark_descendants(parent_id: str) -> None:
        parent = by_id.get(parent_id)
        if parent is None:
            return
        for child_id in parent.child_node_ids:
            descendant_ids.add(child_id)
            mark_descendants(child_id)

    for aid in article_ids:
        mark_descendants(aid)

    for node in tree.nodes:
        if node.node_id in descendant_ids:
            continue
        if node.node_type not in ("paragraph", "list_item"):
            continue
        if node.validation_status != "confirmed" or not node.original_text.strip():
            continue
        pieces = _recursive_split(node.original_text, config)
        hierarchy = _hierarchy_for_node(tree, node)
        for index, (piece, method) in enumerate(pieces, start=1):
            key = f"{tree.source_file}|{node.node_id}|{index}|{node.article_number or ''}|{node.provision_scope}|{piece}"
            chunks.append(LegalChunk(
                chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, key)),
                source_file=tree.source_file,
                source_pdf_sha256=tree.pdf_sha256,
                document_id=tree.pdf_sha256,
                law_name_ar=law.law_name_ar if law is not None else "",
                law_name_fr=law.law_name_fr if law is not None else None,
                chapter=hierarchy[-1] if hierarchy else None,
                chunk_part=index,
                chunk_total=len(pieces),
                text=piece,
                article_number=node.article_number,
                parent_hierarchy=_hierarchy_for_node(tree, node),
                provision_scope=node.provision_scope,
                amending_law=node.amending_law,
                amending_article=node.amending_article,
                target_law=node.target_law,
                target_article=node.target_article,
                page_start=node.page_start,
                page_end=node.page_end,
                source_start=node.source_start,
                source_end=node.source_end,
                pages=tuple(range(node.page_start, node.page_end + 1)),
                language="ar",
                is_official_source=True,
                parent_node_id=node.node_id,
                chunk_method=method,
            ))

    return chunks
