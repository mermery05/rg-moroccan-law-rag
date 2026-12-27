"""Unit tests for full-document structural validation."""

from __future__ import annotations

from datetime import datetime, timezone

from src.ingestion.document_profiler import DocumentProfile
from src.ingestion.structural_validator import validate_structure
from src.ingestion.text_preprocessor import preprocess_document


def _make_profile(
    *,
    hierarchy: list[dict],
    article_styles: list[str] | None = None,
) -> DocumentProfile:
    styles = article_styles or ["label_first"]
    return DocumentProfile(
        document_type="law",
        language="ar",
        hierarchy_levels=hierarchy,
        article_heading_patterns=[
            {
                "pattern_name": style,
                "description": f"Pattern {style}",
                "format_style": style,
                "examples": [{"page": 1, "example": "المادة 1"}],
                "status": "observed",
            }
            for style in styles
        ],
        source_file="fixture.pdf",
        content_hash="abc123",
        sample_pages_used=[1],
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def test_different_document_hierarchies_and_parent_relationships() -> None:
    # Code du Travail style: الكتاب -> الباب -> المادة
    content = (
        "[[PDF_PAGE:1]]\n"
        "# الكتاب الأول: الاتفاقيات المتعلقة بالشغل\n"
        "## الباب الأول: أحكام عامة\n"
        "### المادة 1\n"
        "تسري أحكام هذا القانون على الأشخاص المرتبطين بعقد شغل.\n"
    )
    profile = _make_profile(
        hierarchy=[
            {
                "level_name": "الكتاب",
                "rank": 1,
                "parent_level": None,
                "examples": [{"page": 1, "example": "الكتاب الأول"}],
                "status": "observed",
            },
            {
                "level_name": "الباب",
                "rank": 2,
                "parent_level": "الكتاب",
                "examples": [{"page": 1, "example": "الباب الأول"}],
                "status": "observed",
            },
        ]
    )
    report = validate_structure(preprocess_document(content), profile)

    hier = [c for c in report.confirmed if c.kind == "hierarchy_heading"]
    assert [h.level for h in hier] == ["الكتاب", "الباب"]
    assert hier[1].parent_id == hier[0].candidate_id

    arts = [c for c in report.confirmed if c.kind == "article_heading"]
    assert len(arts) == 1
    assert arts[0].article_number == "1"
    assert arts[0].parent_id == hier[1].candidate_id


def test_normal_and_number_first_article_headings() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "## الباب الأول: مجال التطبيق\n"
        "### المادة 1\n"
        "نص المادة الأولى.\n"
        "2 المادة\n"
        "نص المادة الثانية بصيغة الرقم أولا.\n"
    )
    profile = _make_profile(
        hierarchy=[
            {
                "level_name": "الباب",
                "rank": 1,
                "parent_level": None,
                "examples": [{"page": 1, "example": "الباب الأول"}],
                "status": "observed",
            }
        ],
        article_styles=["label_first", "number_first"],
    )
    report = validate_structure(preprocess_document(content), profile)

    articles = [c for c in report.confirmed if c.kind == "article_heading"]
    assert [a.article_number for a in articles] == ["1", "2"]


def test_distinguishes_articles_from_cross_references_and_lists() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "المادة 5\n"
        "يراد بما يلي لأجل تطبيق هذا القانون:\n"
        "1. معطيات ذات طابع شخصي.\n"
        "2. معالجة المعطيات.\n"
        "المادة 5 أعلاه، تطبق على جميع المعالجات.\n"
    )
    profile = _make_profile(hierarchy=[])
    report = validate_structure(preprocess_document(content), profile)

    confirmed_articles = [c for c in report.confirmed if c.kind == "article_heading"]
    assert len(confirmed_articles) == 1
    assert confirmed_articles[0].article_number == "5"

    lists = [c for c in report.confirmed if c.kind == "list_item"]
    assert len(lists) == 2

    rejected_xrefs = [c for c in report.rejected if "cross_reference" in c.reasons]
    assert len(rejected_xrefs) == 1


def test_duplicate_article_numbers_in_different_scopes() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "المادة 10\n"
        "النص الأصلي للمادة العاشرة.\n"
        "تغير وتتمم أحكام القانون كما يلي:\n"
        "«المادة 10\n"
        "النص المعدل داخل التعديل.»\n"
        "ملحق 1\n"
        "المادة 10\n"
        "مقتضى داخل الملحق.\n"
    )
    profile = _make_profile(hierarchy=[])
    report = validate_structure(preprocess_document(content), profile)

    all_articles = [c for c in report.confirmed if c.kind == "article_heading"]
    scopes = [a.scope for a in all_articles]
    assert "main" in scopes
    assert "amendment_quote" in scopes
    assert "annex:1" in scopes
    # Must NOT be flagged as duplicate_article_number error in same scope
    dup_errors = [i for i in report.issues if i.kind == "duplicate_article_number"]
    assert dup_errors == []


def test_ambiguous_malformed_headings_and_hierarchy_consistency() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "الفرع الأول: فرع بدون كتاب أو باب\n"
        "المادة 1\n"
        "المادة 3\n"
        "نص المادة الثالثة.\n"
        "المادة 4 \ufffd\n"
        "نص مشوه.\n"
    )
    profile = _make_profile(
        hierarchy=[
            {
                "level_name": "الكتاب",
                "rank": 1,
                "parent_level": None,
                "examples": [{"page": 1, "example": "الكتاب الأول"}],
                "status": "observed",
            },
            {
                "level_name": "الفرع",
                "rank": 2,
                "parent_level": "الكتاب",
                "examples": [{"page": 1, "example": "الفرع الأول"}],
                "status": "observed",
            },
        ]
    )
    report = validate_structure(preprocess_document(content), profile)

    issue_kinds = {i.kind for i in report.issues}
    assert "inconsistent_hierarchy" in issue_kinds
    assert "ambiguous_article_boundary" in issue_kinds
    assert "article_numbering_gap" in issue_kinds
    assert "ocr_corrupted_heading" in issue_kinds
    assert any(c.kind == "article_heading" and c.article_number == "4" for c in report.uncertain)


def test_ocr_flag_alignment_after_preceding_soft_wrap_joins() -> None:
    # Spaced Arabic letters ("ا ل م ا د ة") trigger OCR flag on original line 6,
    # even though lines 2-3 and 4-5 are joined by soft-wrap normalization above it.
    content = (
        "[[PDF_PAGE:1]]\n"
        "المادة 1\n"
        "يجب على كل شخص ذاتي أو اعتباري يحترم جميع المقتضيات القانونية\n"
        "المعمول بها في هذا المجال.\n"
        "كما يتعين عليه تقديم جميع الوثائق والمعلومات اللازمة للسلطة\n"
        "المختصة عند الطلب.\n"
        "ا ل ق ا ن و ن رقم 55\n"
    )
    profile = _make_profile(hierarchy=[])
    preprocessed = preprocess_document(content, source_file="ocr_shift.pdf")
    report = validate_structure(preprocessed, profile)

    flagged_lines = [
        c
        for c in report.uncertain
        if "ocr_flag" in c.reasons and "ا ل ق ا ن و ن" in c.original_text
    ]
    assert len(flagged_lines) == 1
    assert flagged_lines[0].source_lines == (6,)


def test_amendment_quotation_followed_by_normal_article_without_hierarchy_heading() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "المادة 10\n"
        "تغير وتتمم أحكام المادة 5 من القانون رقم 09.08 كما يلي:\n"
        "«المادة 5\n"
        "النص المعدل داخل التعديل.»\n"
        "المادة 11\n"
        "تسري أحكام هذا القانون فورا.\n"
    )
    profile = _make_profile(hierarchy=[])
    report = validate_structure(preprocess_document(content), profile)

    articles = {c.article_number: c for c in report.confirmed if c.kind == "article_heading"}
    assert articles["10"].scope == "main"
    assert articles["5"].scope == "amendment_quote"
    assert articles["11"].scope == "main"


def test_consolidated_edition_front_matter_does_not_poison_main_scope() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "القانون رقم 103.12 المتعلق بمؤسسات الائتمان\n"
        "صيغة محينة بتاريخ 31 مارس 2022\n"
        "كما تم تغييره وتتميمه بالقانون رقم 44.20.\n"
        "المادة 1\n"
        "تعتبر مؤسسات للائتمان الأشخاص الاعتبارية.\n"
    )
    profile = _make_profile(hierarchy=[])
    report = validate_structure(preprocess_document(content), profile)

    articles = [c for c in report.confirmed if c.kind == "article_heading"]
    assert len(articles) == 1
    assert articles[0].article_number == "1"
    assert articles[0].scope == "main"


def test_prose_with_hierarchy_prefix_not_classified_as_heading_while_genuine_headings_are() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "الباب الأول: أحكام عامة\n"
        "المادة 1\n"
        "القسمة بين الشركاء تتم بالتراضي.\n"
        "الباب الذي ينظم هذا العقد يتضمن عدة شروط\n"
        "القسم الثاني: العقود الخاصة\n"
    )
    profile = _make_profile(
        hierarchy=[
            {
                "level_name": "الباب",
                "rank": 1,
                "parent_level": None,
                "examples": [{"page": 1, "example": "الباب الأول: أحكام عامة"}],
                "status": "observed",
            },
            {
                "level_name": "القسم",
                "rank": 2,
                "parent_level": "الباب",
                "examples": [{"page": 1, "example": "القسم الثاني: العقود الخاصة"}],
                "status": "observed",
            },
        ]
    )
    report = validate_structure(preprocess_document(content), profile)

    hier_headings = [c for c in report.confirmed if c.kind == "hierarchy_heading"]
    assert [h.original_text for h in hier_headings] == [
        "الباب الأول: أحكام عامة",
        "القسم الثاني: العقود الخاصة",
    ]
    assert not any(
        "القسمة" in c.original_text or "الباب الذي" in c.original_text
        for c in hier_headings
    )


def test_fallback_preprocessed_page_without_normalized_lines() -> None:
    from src.ingestion.text_preprocessor import OcrFlag, PreprocessedDocument, PreprocessedPage

    flag = OcrFlag(page=1, line_number=2, reason="replacement_character", excerpt="المادة 1 \ufffd")
    page = PreprocessedPage(
        page_number=1,
        original_text="المقدمة\nالمادة 1 \ufffd",
        normalized_text="المقدمة\nالمادة 1 \ufffd",
        matching_text="المقدمة\nالمادة 1",
        char_start=0,
        char_end=17,
        ocr_flags=(flag,),
        normalized_lines=(),
    )
    doc = PreprocessedDocument(
        source_file="fallback.pdf",
        preprocessing_version="1.0.0",
        original_text=page.original_text,
        normalized_text=page.normalized_text,
        matching_text=page.matching_text,
        pages=(page,),
        ocr_flags=(flag,),
    )
    report = validate_structure(doc, _make_profile(hierarchy=[]))
    assert any(c.kind == "article_heading" and c.article_number == "1" for c in report.uncertain)


def test_adversarial_quoted_amendment_with_multiline_and_internal_cross_references() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "المادة 5\n"
        "النص الأصلي للمادة الخامسة.\n"
        "المادة 10\n"
        "تغير وتتمم أحكام المادة 5 وتضاف المادة 5 مكرر كما يلي:\n"
        "«المادة 5\n"
        "فقرة أولى داخل التعديل.\n"
        "المادة 3 أعلاه، تطبق في هذا الإطار.\n"
        "فقرة ثانية طبقا للمادة 4 من هذا القانون.\n"
        "المادة 5 مكرر\n"
        "مقتضى جديد مضاف.»\n"
        "المادة 11\n"
        "حكم ختامي في المتن الأصلي.\n"
    )
    report = validate_structure(preprocess_document(content), _make_profile(hierarchy=[]))

    confirmed_articles = [(c.article_number, c.scope) for c in report.confirmed if c.kind == "article_heading"]
    assert confirmed_articles == [
        ("5", "main"),
        ("10", "main"),
        ("5", "amendment_quote"),
        ("5 مكرر", "amendment_quote"),
        ("11", "main"),
    ]
    assert any(
        c.kind == "article_heading" and "المادة 3 أعلاه" in c.original_text
        for c in report.rejected
    )


def test_malformed_unclosed_amendment_quote_warns_instead_of_poisoning_main_body() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "المادة 10\n"
        "تغير وتتمم أحكام المادة 5 كما يلي:\n"
        "«المادة 5\n"
        "نص معدل بدون علامة إغلاق.\n"
        "المادة 11\n"
        "نص المادة الحادية عشرة.\n"
    )
    report = validate_structure(preprocess_document(content), _make_profile(hierarchy=[]))

    issue_kinds = {i.kind for i in report.issues}
    assert "unclosed_amendment_quote" in issue_kinds
    art_11 = [c for c in report.uncertain if c.kind == "article_heading" and c.article_number == "11"]
    assert len(art_11) == 1
    assert art_11[0].scope == "main"


def test_unquoted_amendment_followed_by_skipped_main_article_flags_ambiguous_boundary() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "المادة 10\n"
        "تنسخ وتعوض أحكام المادة 5 كما يلي:\n"
        "المادة 5\n"
        "النص الجديد للمادة الخامسة.\n"
        "المادة 12\n"
        "مقتضى رئيسي بعد فجوة رقمية.\n"
    )
    report = validate_structure(preprocess_document(content), _make_profile(hierarchy=[]))

    issue_kinds = {i.kind for i in report.issues}
    assert "ambiguous_amendment_boundary" in issue_kinds
    assert "article_numbering_gap" in issue_kinds
    art_12 = [c for c in report.uncertain if c.kind == "article_heading" and c.article_number == "12"]
    assert len(art_12) == 1
    assert art_12[0].scope == "main"


def test_bulleted_repeal_items_are_list_items_not_articles() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "# المادة 196 تنسخ أحكام:\n"
        "- المادة 5 والفقرة الثالثة من المادة 6 والمواد 11 و22 من القانون رقم 58.90.\n"
        "* Article 5 du décret précédent.\n"
    )
    report = validate_structure(preprocess_document(content), _make_profile(hierarchy=[]))

    articles = [c for c in report.confirmed if c.kind == "article_heading"]
    assert [a.article_number for a in articles] == ["196"]
    lists = [c for c in report.confirmed if c.kind == "list_item"]
    assert len(lists) == 2


def test_multiple_structural_headings_on_one_line_and_prose_negative_cases() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "# القانون رقم55.19 يتعلق بتبسيط المساطر والإجراءات الإدارية الباب الأول: أحكام عامة\n"
        "## المادة الأولى\n"
        "يجب تطبيق أحكام الباب الأول والمادة 5 من هذا القانون.\n"
        "# الباب الثاني حقوق الشخص المعني المادة 5 الحق في الإخبار أثناء تجميع المعطيات الشخصية\n"
        "# شرح أحكام المادة 5 من هذا القانون\n"
    )
    profile = _make_profile(
        hierarchy=[
            {
                "level_name": "الباب",
                "rank": 1,
                "parent_level": None,
                "examples": [{"page": 1, "example": "الباب الأول: أحكام عامة"}],
                "status": "observed",
            }
        ]
    )
    report = validate_structure(preprocess_document(content), profile)

    hier = [c for c in report.confirmed if c.kind == "hierarchy_heading"]
    assert len(hier) == 2
    assert hier[0].original_text == "الباب الأول: أحكام عامة"
    assert hier[1].original_text == "# الباب الثاني حقوق الشخص المعني"

    arts = [c for c in report.confirmed if c.kind == "article_heading"]
    assert [(a.article_number, a.parent_label) for a in arts] == [
        ("5", "# الباب الثاني حقوق الشخص المعني"),
    ]
    assert arts[0].source_lines == hier[1].source_lines


def test_canonical_hierarchy_arabic_aliases_from_legacy_profile_label() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "الكتاب الأول: التنظيم العام\n"
        "القسم الأول: أحكام عامة\n"
        "الباب الأول: نطاق التطبيق\n"
        "الفرع الأول: التعاريف\n"
        "المادة 1\n"
        "نص المادة.\n"
    )
    profile = _make_profile(
        hierarchy=[
            {
                "level_name": "Book (Kitab)",
                "canonical_level": "book",
                "aliases": ["الكتاب", "Livre", "Kitab"],
                "rank": 1,
                "parent_level": None,
                "parent_canonical_level": "document_root",
                "examples": [{"page": 1, "example": "الكتاب الأول: التنظيم العام"}],
                "status": "observed",
            },
            {
                "level_name": "Section (Qism)",
                "canonical_level": "section",
                "aliases": ["القسم", "Section", "Qism"],
                "rank": 2,
                "parent_level": "Book (Kitab)",
                "parent_canonical_level": "book",
                "examples": [{"page": 1, "example": "القسم الأول: أحكام عامة"}],
                "status": "observed",
            },
            {
                "level_name": "Chapter (Bab)",
                "canonical_level": "chapter",
                "aliases": ["الباب", "Chapitre", "Bab"],
                "rank": 3,
                "parent_level": "Section (Qism)",
                "parent_canonical_level": "section",
                "examples": [{"page": 1, "example": "الباب الأول: نطاق التطبيق"}],
                "status": "observed",
            },
            {
                "level_name": "Branch (Far)",
                "canonical_level": "branch",
                "aliases": ["الفرع", "Sous-section", "Far"],
                "rank": 4,
                "parent_level": "Chapter (Bab)",
                "parent_canonical_level": "chapter",
                "examples": [{"page": 1, "example": "الفرع الأول: التعاريف"}],
                "status": "observed",
            },
        ]
    )

    report = validate_structure(preprocess_document(content), profile)
    hierarchy = [c for c in report.confirmed if c.kind == "hierarchy_heading"]
    assert [c.level for c in hierarchy] == ["الكتاب", "القسم", "الباب", "الفرع"]
    assert report.summary["hierarchy_confirmed"] == 4


def test_canonical_hierarchy_french_aliases_and_missing_levels() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "Livre I: Principes généraux\n"
        "Chapitre Premier: Champ d'application\n"
        "Section spéciale\n"
        "Article 1\n"
        "Texte de l'article.\n"
    )
    profile = _make_profile(
        hierarchy=[
            {
                "level_name": "Livre",
                "canonical_level": "book",
                "aliases": ["Livre", "الكتاب", "Book"],
                "rank": 1,
                "parent_level": None,
                "parent_canonical_level": "document_root",
                "examples": [{"page": 1, "example": "Livre I: Principes généraux"}],
                "status": "observed",
            },
            {
                "level_name": "Chapitre",
                "canonical_level": "chapter",
                "aliases": ["Chapitre", "الباب", "Chapter"],
                "rank": 2,
                "parent_level": "Livre",
                "parent_canonical_level": "book",
                "examples": [{"page": 1, "example": "Chapitre Premier: Champ d'application"}],
                "status": "observed",
            },
        ]
    )

    report = validate_structure(preprocess_document(content), profile)
    hierarchy = [c for c in report.confirmed if c.kind == "hierarchy_heading"]
    assert [c.level for c in hierarchy] == ["livre", "chapitre"]

    unprofiled = [c for c in report.uncertain if c.original_text == "Section spéciale"]
    assert unprofiled
    assert "level_not_in_profile" in unprofiled[0].reasons


def test_fasl_is_article_unless_profile_marks_it_hierarchy() -> None:
    article_doc = preprocess_document(
        "[[PDF_PAGE:1]]\nالفصل 12\nنص الفصل.\n",
        source_file="chapter-or-article.pdf",
    )
    article_profile = _make_profile(hierarchy=[])
    article_report = validate_structure(article_doc, article_profile)
    assert any(c.kind == "article_heading" and c.article_number == "12" for c in article_report.confirmed)

    hierarchy_doc = preprocess_document(
        "[[PDF_PAGE:1]]\nالفصل الأول: أحكام عامة\nالمادة 12\nنص المادة.\n",
        source_file="chapter-and-article.pdf",
    )
    hierarchy_profile = _make_profile(
        hierarchy=[
            {
                "level_name": "الفصل",
                "canonical_level": "chapter",
                "aliases": ["الفصل", "Chapitre", "Chapter"],
                "rank": 1,
                "parent_level": None,
                "parent_canonical_level": "document_root",
                "examples": [{"page": 1, "example": "الفصل الأول: أحكام عامة"}],
                "status": "observed",
            }
        ]
    )
    hierarchy_report = validate_structure(hierarchy_doc, hierarchy_profile)
    assert any(c.kind == "hierarchy_heading" and c.original_text == "الفصل الأول: أحكام عامة" for c in hierarchy_report.confirmed)


def test_suspected_footnote_glued_article_numbers_positive_and_negative() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "المادة 10\n"
        "نص المادة العاشرة.\n"
        "المادة 111\n"
        "نص المادة الحادية عشرة مع حاشية.\n"
        "المادة 12\n"
        "نص المادة الثانية عشرة.\n"
        "المادة 12-1\n"
        "مادة مضافة.\n"
        "المادة 100\n"
        "مادة في قسم جديد يبدأ بترقيم مئوي.\n"
    )
    report = validate_structure(preprocess_document(content), _make_profile(hierarchy=[]))

    glued = [
        c
        for c in report.uncertain
        if c.kind == "article_heading" and "suspected_footnote_glued_number" in c.reasons
    ]
    assert [c.article_number for c in glued] == ["111"]
    assert any(i.kind == "suspected_footnote_glued_number" for i in report.issues)

    # Legitimate inserted article (12-1) and legitimate jump (100) remain confirmed
    confirmed_nums = [c.article_number for c in report.confirmed if c.kind == "article_heading"]
    assert confirmed_nums == ["10", "12", "12-1", "100"]


def test_repeated_running_header_does_not_reset_article_across_pages() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "القانون رقم 103.12\n"
        "القسم الأول: أحكام عامة\n"
        "المادة 10\n"
        "يبدأ النص في الصفحة الأولى\n"
        "[[PDF_PAGE:2]]\n"
        "القانون رقم 103.12\n"
        "ويستمر النص في الصفحة الثانية.\n"
        "2\n"
    )
    profile = _make_profile(
        hierarchy=[
            {
                "level_name": "القسم",
                "rank": 1,
                "parent_level": None,
                "examples": [{"page": 1, "example": "القسم الأول: أحكام عامة"}],
                "status": "observed",
            }
        ]
    )
    report = validate_structure(preprocess_document(content), profile)

    articles = [c for c in report.confirmed if c.kind == "article_heading"]
    assert [a.article_number for a in articles] == ["10"]
    assert len([c for c in report.confirmed if c.kind == "hierarchy_heading"]) == 1

    page_two_header = [
        c
        for c in report.confirmed
        if c.kind == "page_furniture"
        and c.page == 2
        and c.original_text == "القانون رقم 103.12"
    ]
    assert len(page_two_header) == 1

    continuation = [
        c
        for c in report.confirmed
        if c.kind == "paragraph" and "الصفحة الثانية" in c.original_text
    ]
    assert len(continuation) == 1
    assert continuation[0].parent_id == articles[0].candidate_id


def test_single_page_edge_section_headers_are_treated_as_furniture() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "القسم الأول: أحكام عامة\n"
        "المادة 10\n"
        "يبدأ النص.\n"
        "[[PDF_PAGE:2]]\n"
        "القسم الأول - أحكام عامة\n"
        "يكمل النص في الصفحة الثانية.\n"
        "[[PDF_PAGE:3]]\n"
        "القسم الثاني - أحكام خاصة\n"
        "المادة 11\n"
        "نص المادة الحادية عشرة.\n"
        "القسم الثاني\n"
        "أحكام خاصة\n"
        "المادة 12\n"
        "نص المادة الثانية عشرة.\n"
    )
    profile = _make_profile(
        hierarchy=[
            {
                "level_name": "القسم",
                "rank": 1,
                "parent_level": None,
                "examples": [{"page": 1, "example": "القسم الأول: أحكام عامة"}],
                "status": "observed",
            }
        ]
    )
    report = validate_structure(preprocess_document(content), profile)

    hierarchy = [c for c in report.confirmed if c.kind == "hierarchy_heading"]
    assert [h.original_text for h in hierarchy] == [
        "القسم الأول: أحكام عامة",
        "القسم الثاني",
    ]

    furniture_texts = [c.original_text for c in report.confirmed if c.kind == "page_furniture"]
    assert "القسم الأول - أحكام عامة" in furniture_texts
    assert "القسم الثاني - أحكام خاصة" in furniture_texts

    articles = {c.article_number: c for c in report.confirmed if c.kind == "article_heading"}
    assert articles["10"].parent_id == hierarchy[0].candidate_id
    assert articles["11"].parent_id == hierarchy[0].candidate_id
    assert articles["12"].parent_id == hierarchy[1].candidate_id

    continuation = [
        c
        for c in report.confirmed
        if c.kind == "paragraph" and "الصفحة الثانية" in c.original_text
    ]
    assert len(continuation) == 1
    assert continuation[0].parent_id == articles["10"].candidate_id


def test_numbered_list_with_layout_control_character_is_recognized() -> None:
    content = (
        "[[PDF_PAGE:1]]\n"
        "المادة 180\n"
        "يجوز موافاة الوكالات بالمعلومات التالية:\n"
        "1. عمليات الائتمان؛\n"
        "2. أخذ مساهمة في مؤسسة ائتمان؛\n"
        "3. تفويت الأصول أو الديون؛\n"
        "4.\x07 عقود تقديم الخدمات؛\n"
        "5. دراسة وإبرام العقود.\n"
    )
    report = validate_structure(preprocess_document(content), _make_profile(hierarchy=[]))

    articles = [c for c in report.confirmed if c.kind == "article_heading"]
    assert [a.article_number for a in articles] == ["180"]
    items = [c for c in report.confirmed if c.kind == "list_item"]
    assert [item.original_text.split()[0] for item in items] == ["1.", "2.", "3.", "4.\x07", "5."]
    assert "\x07" in items[3].original_text




