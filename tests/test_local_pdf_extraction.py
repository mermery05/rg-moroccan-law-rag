from __future__ import annotations

import json
from pathlib import Path

import fitz

from src.ingestion.local_pdf_extractor import extract_pdf_with_pymupdf
from src.ingestion.legal_document_tree import build_legal_document_tree
from src.ingestion.document_profiler import DocumentProfile


def _test_profile(source_file: str) -> DocumentProfile:
    return DocumentProfile(
        document_type="law", language="ar", hierarchy_levels=[],
        article_heading_patterns=[{"pattern_name":"label-first","description":"Article","format_style":"label_first","examples":[{"page":1,"example":"المادة 1"}],"status":"observed"}],
        paragraph_and_list_patterns=[], front_matter_patterns=[], annex_patterns=[], repeated_artifacts=[], special_cases_and_uncertainties=[],
        source_file=source_file, content_hash="test", sample_pages_used=[1], created_at="2026-12-10T00:00:00+00:00",
    )


def _make_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((80, 80), "Article 1", fontsize=16)
    page.insert_text((80, 120), "The administration must respect the legal deadlines.", fontsize=11)
    doc.save(str(path))
    doc.close()


def test_pymupdf_extracts_arabic_text_and_geometry(tmp_path: Path) -> None:
    pdf = tmp_path / "arabic-test.pdf"
    _make_pdf(pdf)

    extracted = extract_pdf_with_pymupdf(pdf)

    assert extracted.page_count == 1
    assert extracted.extraction_method == "pymupdf-native"
    assert "Article 1" in extracted.text
    assert extracted.pages[0].blocks
    block = extracted.pages[0].blocks[0]
    assert block.page_number == 1
    assert block.source_start >= 0
    assert block.source_end >= block.source_start
    assert len(block.bbox) == 4


def test_page_markers_source_offsets_and_serialization(tmp_path: Path) -> None:
    pdf = tmp_path / "page-marker-test.pdf"
    doc = fitz.open()
    doc.new_page(width=595, height=842)
    doc[0].insert_text((80, 80), "Article 2", fontsize=16)
    doc.save(str(pdf))
    doc.close()

    extracted = extract_pdf_with_pymupdf(pdf)
    tree = build_legal_document_tree(extracted, profile=_test_profile(extracted.source_file))

    assert "[[PDF_PAGE:1]]" in extracted.text
    assert extracted.pages[0].source_start == 0
    assert extracted.pages[0].source_end >= extracted.pages[0].source_start
    assert tree.source_file == pdf.name
    assert tree.root_node_id
    assert tree.nodes
    payload = json.loads(tree.model_dump_json())
    assert payload["source_file"] == pdf.name
    assert payload["nodes"]


def test_native_extraction_does_not_invent_uncertain_legality(tmp_path: Path) -> None:
    pdf = tmp_path / "uncertain.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((80, 80), "10 61 Footnote", fontsize=11)
    page.insert_text((80, 120), "Amendment history without a heading", fontsize=11)
    doc.save(str(pdf))
    doc.close()

    extracted = extract_pdf_with_pymupdf(pdf)
    tree = build_legal_document_tree(extracted, profile=_test_profile(extracted.source_file))

    assert "61" in extracted.text
    article_nodes = [n for n in tree.nodes if n.node_type == "article_heading"]
    assert not any(n.article_number == "61" for n in article_nodes)
