from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from src.ingestion.document_profiler import DocumentProfile
from src.ingestion.legal_document_tree import LegalDocumentTree, LegalTreeNode, build_legal_document_tree
from src.ingestion.local_pdf_extractor import CanonicalPdfDocument
from src.ingestion.recursive_legal_chunker import ChunkConfig, chunk_legal_document_tree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BANKING_BASE = "loi bancaire ar 22 V2 web"
FINAL_CHUNKS_DIR = PROJECT_ROOT / "data" / "qalam_final_chunks"


@pytest.fixture(scope="module")
def banking_tree_and_chunks():
    canonical = FINAL_CHUNKS_DIR / f"{BANKING_BASE}.canonical.json"
    profile_path = FINAL_CHUNKS_DIR / f"{BANKING_BASE}.profile.json"
    if not canonical.exists() or not profile_path.exists():
        pytest.skip("Frozen Banking Qalam artifacts are not available")

    extracted = CanonicalPdfDocument.model_validate_json(
        canonical.read_text(encoding="utf-8")
    )
    profile = DocumentProfile.model_validate_json(
        profile_path.read_text(encoding="utf-8")
    )
    tree = build_legal_document_tree(extracted, profile=profile)
    chunks = chunk_legal_document_tree(tree, ChunkConfig(max_chars=1600, overlap_chars=0))
    return extracted, tree, chunks


def _normalize_for_coverage(text: str) -> str:
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069]",
        "",
        text,
    )
    return re.sub(r"\s+", "", text)


class _Line:
    text = "المادة 1"
    font = "TestFont"
    size = 12.0
    direction = "rtl"
    confidence = 0.99


class _Block:
    kind = "text"
    text = "المادة 1\nنص المادة."
    bbox = (10.0, 20.0, 100.0, 80.0)
    confidence = 0.98
    reading_index = 0
    lines = [_Line()]


class _Page:
    number = 1
    width = 595.0
    height = 842.0
    text = "المادة 1\nنص المادة."
    blocks = [_Block()]
    lines = [_Line()]
    tables = []
    images = []
    needs_ocr = False
    confidence = 0.99
    reasons = []


class _Document:
    pages = [_Page()]
    text = "[[PDF_PAGE:1]]\nالمادة 1\nنص المادة."


def test_qalam_adapter_shape_with_real_api(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("qalam")

    import qalam
    monkeypatch.setattr(qalam, "Document", lambda path: _Document())

    from src.ingestion.qalam_extractor import extract_pdf_with_qalam

    pdf = tmp_path / "qalam.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    extracted = extract_pdf_with_qalam(pdf)

    assert extracted.extraction_method == "qalam-native"
    assert extracted.page_count == 1
    assert extracted.pages[0].page_number == 1
    assert extracted.pages[0].blocks[0].bbox == (10.0, 20.0, 100.0, 80.0)
    assert extracted.pages[0].blocks[0].confidence == 0.98
    assert extracted.pages[0].blocks[0].text == "المادة 1\nنص المادة."


def test_recursive_chunker_no_text_loss_and_hierarchy() -> None:
    tree = LegalDocumentTree(
        source_file="law.pdf",
        pdf_sha256="abc",
        extraction_method="qalam-native",
        root_node_id="root",
        nodes=[
            LegalTreeNode(
                node_id="root", node_type="document_root", canonical_level="document_root",
                original_text="", normalized_text="", page_start=1, page_end=1,
                source_start=0, source_end=0, parent_node_id=None, child_node_ids=["art"],
                provision_scope="main", validation_status="confirmed",
            ),
            LegalTreeNode(
                node_id="art", node_type="article_heading", article_number="5",
                original_text="المادة 5\nالفقرة الأولى.\n\nالفقرة الثانية.",
                normalized_text="المادة 5\nالفقرة الأولى.\n\nالفقرة الثانية.",
                page_start=1, page_end=1, source_start=0, source_end=50,
                source_lines=(1, 2, 3), parent_node_id="root", child_node_ids=[],
                provision_scope="main", validation_status="confirmed",
            ),
        ],
        page_count=1,
        profile_version="1.0.0",
        preprocessing_version="1.0.0",
        validated_at="2026-12-10T00:00:00+00:00",
    )

    chunks = chunk_legal_document_tree(tree, ChunkConfig(max_chars=25, overlap_chars=0))

    assert chunks
    assert "".join(c.text for c in chunks).replace("\n", "")
    assert all(c.article_number == "5" for c in chunks)
    assert all(c.source_pdf_sha256 == "abc" for c in chunks)
    assert all(c.parent_node_id == "art" for c in chunks)


def test_banking61_amendment_footnote_is_not_promoted() -> None:
    from src.ingestion.document_profiler import DocumentProfile
    from src.ingestion.structural_validator import validate_structure
    from src.ingestion.text_preprocessor import preprocess_document

    content = "[[PDF_PAGE:37]]\nالمادة 61\nغيرت المادة 61 بموجب أحكام المادة الأولى من القانون 44.20.\n"
    profile = DocumentProfile(
        document_type="law", language="ar", hierarchy_levels=[],
        article_heading_patterns=[{"pattern_name":"label-first","description":"Article","format_style":"label_first","examples":[{"page":37,"example":"المادة 61"}],"status":"observed"}],
        paragraph_and_list_patterns=[], front_matter_patterns=[], annex_patterns=[], repeated_artifacts=[], special_cases_and_uncertainties=[],
        source_file="banking.pdf", content_hash="test", sample_pages_used=[37], created_at="2026-12-10T00:00:00+00:00",
    )
    report = validate_structure(preprocess_document(content), profile)

    assert not any(c.kind == "article_heading" and c.status == "confirmed" and c.article_number == "61" for c in report.confirmed)


def test_real_law55_qalam_extraction_has_pages_and_markers(tmp_path: Path) -> None:
    pytest.importorskip("qalam")
    pdf = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "قانون_تبسيط_المساطر_والإجراءات_الإدارية_(المغرب)_رقم_55.19.pdf"
    )
    if not pdf.exists():
        pytest.skip("Law 55.19 PDF not available")

    from src.ingestion.qalam_extractor import extract_pdf_with_qalam

    extracted = extract_pdf_with_qalam(pdf)
    tree = build_legal_document_tree(extracted, profile=DocumentProfile(
        document_type="law", language="ar", hierarchy_levels=[],
        article_heading_patterns=[{"pattern_name":"label-first","description":"Article","format_style":"label_first","examples":[{"page":1,"example":"المادة 1"}],"status":"observed"}],
        paragraph_and_list_patterns=[], front_matter_patterns=[], annex_patterns=[], repeated_artifacts=[], special_cases_and_uncertainties=[],
        source_file=extracted.source_file, content_hash="test", sample_pages_used=[1], created_at="2026-12-10T00:00:00+00:00",
    ))

    assert extracted.page_count == 14
    assert "[[PDF_PAGE:1]]" in extracted.text
    assert "[[PDF_PAGE:14]]" in extracted.text
    assert tree.page_count == 14


def test_no_text_loss_on_sentence_split() -> None:
    tree = LegalDocumentTree(
        source_file="law.pdf", pdf_sha256="abc", extraction_method="qalam-native",
        root_node_id="root",
        nodes=[
            LegalTreeNode(node_id="root", node_type="document_root", original_text="", normalized_text="", page_start=1, page_end=1, validation_status="confirmed"),
            LegalTreeNode(node_id="n1", node_type="paragraph", original_text="الجملة الأولى. الجملة الثانية. الجملة الثالثة.", normalized_text="الجملة الأولى. الجملة الثانية. الجملة الثالثة.", page_start=1, page_end=1, parent_node_id="root", validation_status="confirmed"),
        ],
        page_count=1, profile_version="1.0.0", preprocessing_version="1.0.0", validated_at="2026-12-10T00:00:00+00:00",
    )

    chunks = chunk_legal_document_tree(tree, ChunkConfig(max_chars=20, overlap_chars=0))
    joined = " ".join(c.text for c in chunks)

    assert "الجملة الأولى." in joined
    assert "الجملة الثانية." in joined
    assert "الجملة الثالثة." in joined


def test_wrapped_list_item_continuation_stays_in_one_legal_unit() -> None:
    tree = LegalDocumentTree(
        source_file="law.pdf",
        pdf_sha256="abc",
        extraction_method="qalam-native",
        root_node_id="root",
        nodes=[
            LegalTreeNode(
                node_id="root", node_type="document_root", canonical_level="document_root",
                original_text="", normalized_text="", page_start=1, page_end=1,
                parent_node_id=None, child_node_ids=["art"], provision_scope="main",
                validation_status="confirmed",
            ),
            LegalTreeNode(
                node_id="art", node_type="article_heading", article_number="180",
                original_text="المادة 180", normalized_text="المادة 180",
                page_start=1, page_end=1, parent_node_id="root", child_node_ids=["item", "cont"],
                provision_scope="main", validation_status="confirmed",
            ),
            LegalTreeNode(
                node_id="item", node_type="list_item",
                original_text="4. عقود تقديم الخدمات التي تبرم مع الغير",
                normalized_text="4. عقود تقديم الخدمات التي تبرم مع الغير",
                page_start=1, page_end=1, parent_node_id="art", child_node_ids=[],
                provision_scope="main", validation_status="confirmed",
            ),
            LegalTreeNode(
                node_id="cont", node_type="paragraph",
                original_text="لتعهد إليه بوظائف تشغيلية مرتبطة بمزاولة نشاطها.",
                normalized_text="لتعهد إليه بوظائف تشغيلية مرتبطة بمزاولة نشاطها.",
                page_start=1, page_end=1, parent_node_id="art", child_node_ids=[],
                provision_scope="main", validation_status="confirmed",
            ),
        ],
        page_count=1,
        profile_version="1.0.0",
        preprocessing_version="1.0.0",
        validated_at="2026-12-10T00:00:00+00:00",
    )

    chunks = chunk_legal_document_tree(tree, ChunkConfig(max_chars=1600, overlap_chars=0))

    assert len(chunks) == 1
    assert "4. عقود تقديم الخدمات التي تبرم مع الغير" in chunks[0].text
    assert "لتعهد إليه بوظائف تشغيلية مرتبطة بمزاولة نشاطها." in chunks[0].text


def test_article_180_restores_both_pages_and_all_five_operations(
    banking_tree_and_chunks,
) -> None:
    extracted, _tree, chunks = banking_tree_and_chunks
    article_chunks = [c for c in chunks if c.article_number == "180"]
    article_chunks.sort(key=lambda c: c.chunk_part)
    joined = "\n".join(c.text for c in article_chunks)

    page_77 = next(p for p in extracted.pages if p.page_number == 77).text.splitlines()
    page_78 = next(p for p in extracted.pages if p.page_number == 78).text.splitlines()
    page_77_body = "\n".join(page_77[14:25])
    page_78_body = "\n".join(page_78[1:25])

    normalized_joined = _normalize_for_coverage(joined)
    assert _normalize_for_coverage(page_77_body) in normalized_joined
    assert _normalize_for_coverage(page_78_body) in normalized_joined

    assert "يلزم بكتمان السر المهني" in joined
    assert "يجوز لمؤسسات الائتمان موافاة وكالات التنقيط" in joined

    operation_markers = [
        "عمليات الائتمان والعمليات المتعلقة",
        "أخذ مساهمة في مؤسسة ائتمان",
        "تفويتات أو تحويات أو رهون الأصول",
        "عقود تقديم الخدمات التي تبرم مع الغير",
        "دراسة وإعداد وإبرام وتنفيذ وتحويل",
    ]
    positions = [joined.index(marker) for marker in operation_markers]
    assert positions == sorted(positions)
    assert "عاوة على الحالات المذكورة أعاه" in joined
    assert "يجب على الوكالات والأشخاص الذين يتلقون معلومات" in joined


def test_article_180_metadata_and_hierarchy_are_preserved(banking_tree_and_chunks) -> None:
    _extracted, tree, chunks = banking_tree_and_chunks
    article_chunks = sorted(
        (c for c in chunks if c.article_number == "180"),
        key=lambda c: c.chunk_part,
    )

    assert len(article_chunks) == 10
    assert [c.chunk_part for c in article_chunks] == list(range(1, 11))
    assert {c.chunk_total for c in article_chunks} == {10}
    assert {c.provision_scope for c in article_chunks} == {"main"}
    assert {c.pages for c in article_chunks} == {(77, 78)}
    assert {c.page_start for c in article_chunks} == {77}
    assert {c.page_end for c in article_chunks} == {78}
    assert {c.source_start for c in article_chunks} == {485}
    assert {c.source_end for c in article_chunks} == {1423}
    assert {c.parent_hierarchy for c in article_chunks} == {
        ("القسم الثامن", "الباب الثاني")
    }
    assert {c.chapter for c in article_chunks} == {"الباب الثاني"}
    assert {c.parent_node_id for c in article_chunks} == {
        "4b570b20-c992-5c2f-9fc8-30c3d69bc8de"
    }
    assert [c.chunk_id for c in article_chunks] == [
        "ac7380ae-5df6-5992-824d-b93b4359d7eb",
        "af1290b8-c138-5722-ae83-bfcb5f528e4b",
        "1efa19c7-1639-57a1-9d09-b5b7ccd9a922",
        "dc72f89b-6b70-5576-931d-77d418e922ce",
        "d4a1ba64-47bd-5588-8781-3190df3640cd",
        "e792fd95-333c-5a79-aeca-dd84dddf197b",
        "dd9111f5-242b-5de9-ac69-e930262a50b7",
        "a305284d-ab81-5cc8-8e0a-0512cb9dd591",
        "d3306ae5-83be-5aa0-9fa8-41fc1b3524db",
        "b66a4c99-6785-5baa-a650-2edcd0691a34",
    ]

    article_node = next(
        n for n in tree.nodes if n.node_type == "article_heading" and n.article_number == "180"
    )
    assert (article_node.page_start, article_node.page_end) == (77, 78)
    assert (article_node.source_start, article_node.source_end) == (485, 1423)
    parent = next(n for n in tree.nodes if n.node_id == article_node.parent_node_id)
    assert parent.original_text == "الباب الثاني"
    grandparent = next(n for n in tree.nodes if n.node_id == parent.parent_node_id)
    assert grandparent.original_text == "القسم الثامن"


def test_non_banking_chunk_hashes_and_manifest_counts_are_unchanged() -> None:
    expected_hashes = {
        "code_travail.chunks.json": "35563fbb6f44756b7fe7f271421126be157446c030049f33d526268715e90db8",
        "1-القانون-رقم-15.95-المتعلق-بمدونة-التجارة.chunks.json": "aeb0a55fcbacc622f993c9233d3f61f84e08d0d74b1c2b1a9fbd50be0e7a5a58",
        "Loi-09-08-Ar.chunks.json": "761a6def0630cfd87e67a698e36e76d4812f611a6d353ac1d0d543a2634e7908",
        "قانون_تبسيط_المساطر_والإجراءات_الإدارية_(المغرب)_رقم_55.19.chunks.json": "5594d11d177dde9e77c4c688c2a02b50a10d1b024c0e33b778326e01871cc650",
    }
    for name, expected in expected_hashes.items():
        path = FINAL_CHUNKS_DIR / name
        assert path.exists(), f"Missing non-Banking chunk artifact: {name}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected

    manifest = json.loads((FINAL_CHUNKS_DIR / "manifest.json").read_text(encoding="utf-8"))
    counts = sorted(document["chunk_count"] for document in manifest["documents"])
    assert counts == [56, 141, 358, 653, 991]
    assert manifest["total_chunks"] == 2199
    assert manifest["unique_chunk_ids"] == 2199
    assert manifest["duplicate_chunk_ids"] == 0

    banking = json.loads((FINAL_CHUNKS_DIR / f"{BANKING_BASE}.chunks.json").read_text(encoding="utf-8"))
    assert len(banking) == 358

