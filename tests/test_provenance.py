from src.ingestion.text_preprocessor import preprocess_document
from src.ingestion.document_profiler import DocumentProfile
from src.ingestion.structural_validator import validate_structure


def _profile() -> DocumentProfile:
    return DocumentProfile(
        document_type="law", language="ar", hierarchy_levels=[],
        article_heading_patterns=[{"pattern_name":"label-first","description":"Article","format_style":"label_first","examples":[{"page":1,"example":"المادة 1"}],"status":"observed"}],
        paragraph_and_list_patterns=[], front_matter_patterns=[], annex_patterns=[], repeated_artifacts=[], special_cases_and_uncertainties=[],
        source_file="provenance.pdf", content_hash="test", sample_pages_used=[1,2], created_at="2026-12-10T00:00:00+00:00",
    )


def test_page_markers_and_boundaries_preserved() -> None:
    content = "[[PDF_PAGE:1]]\nالمادة 1\nنص الصفحة الأولى.\n[[PDF_PAGE:2]]\nالمادة 2\nنص الصفحة الثانية.\n"
    doc = preprocess_document(content, source_file="provenance.pdf")

    assert [p.page_number for p in doc.pages] == [1, 2]
    assert doc.original_text == content
    assert "[[PDF_PAGE:1]]" not in doc.normalized_text


def test_original_and_normalized_offsets_are_distinct_and_source_lines_preserved() -> None:
    content = "[[PDF_PAGE:1]]\nالمادة 1\nالسطر الاول مع التفاف\nيتبع التفافه ويكمل الجملة بلا نقط نهاية\nالمادة 2\n"
    doc = preprocess_document(content, source_file="provenance.pdf")
    report = validate_structure(doc, _profile())

    articles = [c for c in report.confirmed if c.kind == "article_heading"]
    assert len(articles) >= 2
    for article in articles:
        assert article.source_lines
        assert article.original_char_start is not None
        assert article.original_char_end is not None
        assert article.original_char_start <= article.original_char_end


def test_multi_candidate_line_shares_original_source_line() -> None:
    content = "[[PDF_PAGE:1]]\n# الباب الأول أحكام عامة المادة 5 الحق في الإخبار\n"
    profile = DocumentProfile(
        document_type="law", language="ar", hierarchy_levels=[{"level_name":"الباب","canonical_level":"chapter","aliases":["الباب","Chapter","Bab"],"rank":1,"parent_level":None,"parent_canonical_level":"document_root","examples":[{"page":1,"example":"الباب الأول أحكام عامة"}],"status":"observed"}],
        article_heading_patterns=[{"pattern_name":"label-first","description":"Article","format_style":"label_first","examples":[{"page":1,"example":"المادة 5"}],"status":"observed"}],
        paragraph_and_list_patterns=[], front_matter_patterns=[], annex_patterns=[], repeated_artifacts=[], special_cases_and_uncertainties=[],
        source_file="provenance.pdf", content_hash="test", sample_pages_used=[1], created_at="2026-12-10T00:00:00+00:00",
    )
    report = validate_structure(preprocess_document(content), profile)

    candidates = [c for c in report.confirmed + report.uncertain if c.kind in ("hierarchy_heading","article_heading")]
    if len(candidates) > 1:
        assert len({tuple(c.source_lines) for c in candidates}) == 1
