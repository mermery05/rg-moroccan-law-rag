from src.ingestion.document_profiler import DocumentProfile
from src.ingestion.structural_validator import validate_structure
from src.ingestion.text_preprocessor import preprocess_document


def _profile() -> DocumentProfile:
    return DocumentProfile(
        document_type="code",
        language="ar",
        hierarchy_levels=[],
        article_heading_patterns=[
            {
                "pattern_name": "label-first",
                "description": "Article heading",
                "format_style": "label_first",
                "examples": [{"page": 1, "example": "المادة 4"}],
                "status": "observed",
            }
        ],
        paragraph_and_list_patterns=[],
        front_matter_patterns=[],
        annex_patterns=[],
        repeated_artifacts=[],
        special_cases_and_uncertainties=[],
        source_file="commerce.pdf",
        content_hash="test",
        sample_pages_used=[1, 20],
        created_at="2026-12-10T00:00:00+00:00",
    )


def test_law4915_amendment_reference_creates_amendment_scope() -> None:
    content = (
        "[[PDF_PAGE:20]]\n"
        "المادة 78-1\n"
        "نص المادة الأصلية.\n"
        "34- أنظر المادة السادسة من القانون 49.15، السالف الذكر.\n"
    )

    report = validate_structure(preprocess_document(content), _profile())

    amendment = [c for c in report.confirmed + report.uncertain if c.provision_scope == "amendment"]
    assert amendment
    assert amendment[0].amending_law == "49.15"
    assert "explicit_law_reference_page:20" in amendment[0].scope_evidence


def test_law8917_amendment_footnote_does_not_change_main_article_scope() -> None:
    content = (
        "[[PDF_PAGE:9]]\n"
        "المادة 30\n"
        "نص المادة الثلاثين.\n"
        "11- تم تغيير وتتميم المادة 30 أعلاه، بمقتضى المادة الأولى من القانون رقم 89.17، السالف الذكر.\n"
        "المادة 31\n"
        "نص المادة الحادية والثلاثين.\n"
    )

    report = validate_structure(preprocess_document(content), _profile())
    articles = [c for c in report.confirmed if c.kind == "article_heading"]

    assert [c.article_number for c in articles] == ["30", "31"]
    assert all(c.provision_scope == "main" for c in articles)


def test_repeated_article_numbers_in_amendment_scope_not_duplicate_main() -> None:
    content = (
        "[[PDF_PAGE:20]]\n"
        "المادة 4\n"
        "نص المادة الرئيسية.\n"
        "« المادة 4 من القانون 49.15 »\n"
    )

    report = validate_structure(preprocess_document(content), _profile())
    articles = [c for c in report.confirmed + report.uncertain if c.kind == "article_heading"]

    assert any(c.provision_scope == "main" and c.article_number == "4" for c in articles)
    duplicate_issues = [i for i in report.issues if i.kind == "duplicate_article_number"]
    assert duplicate_issues == []
