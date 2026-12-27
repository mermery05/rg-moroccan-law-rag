from src.ingestion.document_profiler import DocumentProfile
from src.ingestion.structural_validator import validate_structure
from src.ingestion.text_preprocessor import preprocess_document


def _profile() -> DocumentProfile:
    return DocumentProfile(
        document_type="law",
        language="bilingual",
        hierarchy_levels=[],
        article_heading_patterns=[{"pattern_name":"label-first","description":"Article","format_style":"label_first","examples":[{"page":1,"example":"المادة 5"}],"status":"observed"}],
        paragraph_and_list_patterns=[],
        front_matter_patterns=[],
        annex_patterns=[],
        repeated_artifacts=[],
        special_cases_and_uncertainties=[],
        source_file="bilingual.pdf",
        content_hash="test",
        sample_pages_used=[1],
        created_at="2026-12-10T00:00:00+00:00",
    )


def test_arabic_plural_dual_and_mention_refs_are_rejected() -> None:
    content = "[[PDF_PAGE:1]]\nالمادة 5\nالمادتين 5 و6 أعلاه\nالمواد 11 و12 أدناه\nوالفقرة الأولى من المادة 20\nالفصل 12\n"
    report = validate_structure(preprocess_document(content), _profile())

    rejected_text = [c.original_text for c in report.rejected]
    assert "المادتين 5 و6 أعلاه" in rejected_text
    assert "المواد 11 و12 أدناه" in rejected_text
    assert "والفقرة الأولى من المادة 20" in rejected_text
    assert any(c.kind == "article_heading" and c.article_number == "5" for c in report.confirmed)


def test_french_article_cross_references_are_rejected_but_real_heading_confirmed() -> None:
    content = "[[PDF_PAGE:1]]\nArticle 5\nSelon l'article 5 ci-dessus.\nArticle 6 ci-dessous.\n"
    report = validate_structure(preprocess_document(content), _profile())

    cross_refs = [c.original_text for c in report.rejected if c.kind == "article_heading"]
    assert "Selon l'article 5 ci-dessus." in cross_refs
    assert "Article 6 ci-dessous." in cross_refs


def test_ordinal_heading_is_not_article_one() -> None:
    content = "[[PDF_PAGE:1]]\nالمادة الأولى\nنص المادة.\n"
    report = validate_structure(preprocess_document(content), _profile())

    ordinals = [c for c in report.confirmed + report.uncertain if c.kind == "article_heading"]
    assert not any(c.article_number == "1" for c in ordinals)
