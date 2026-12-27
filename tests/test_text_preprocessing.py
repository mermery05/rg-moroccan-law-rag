"""Unit tests for conservative, traceable text preprocessing."""

from __future__ import annotations

from src.ingestion.text_preprocessor import (
    PREPROCESSING_VERSION,
    normalize_digits,
    preprocess_document,
)


def test_arabic_and_western_digit_normalization_preserves_original_text() -> None:
    raw = "[[PDF_PAGE:1]]\n\nالمادة ١٢\nتطبق الغرامة من ٥٠٠ إلى 1000 درهم."
    doc = preprocess_document(raw, source_file="digits.pdf")

    assert doc.preprocessing_version == PREPROCESSING_VERSION
    assert doc.original_text == raw
    assert "١٢" in doc.pages[0].original_text
    assert "٥٠٠" in doc.pages[0].normalized_text
    assert "12" in doc.pages[0].matching_text
    assert "500" in doc.pages[0].matching_text
    assert normalize_digits("٠١٢٣٤٥٦٧٨٩۰۱۲") == "0123456789012"


def test_preserves_original_text_and_traces_soft_wrap_and_whitespace() -> None:
    raw = (
        "[[PDF_PAGE:1]]\r\n"
        "المادة 1\r\n"
        "يجب على المشغل أن يحترم جميع المقتضيات القانونية المتعلقة\r\n"
        "بسلامة الأجراء داخل المؤسسة.\r\n\r\n\r\n"
        "فقرة ثانية."
    )
    doc = preprocess_document(raw, source_file="wraps.pdf")

    assert doc.original_text == raw
    page = doc.pages[0]
    assert "المقتضيات القانونية المتعلقة بسلامة الأجراء" in page.normalized_text
    rule_ids = {t.rule_id for t in page.transformations}
    assert "normalize_line_endings" in rule_ids
    assert "rejoin_soft_wrapped_lines" in rule_ids
    assert "collapse_excess_blank_lines" in rule_ids


def test_repeated_header_footer_and_page_number_detection_without_deletion() -> None:
    raw = (
        "[[PDF_PAGE:1]]\n"
        "الجريدة الرسمية - المملكة المغربية\n"
        "المادة 1\n"
        "نص المادة الأولى.\n"
        "- 1 -\n\n"
        "[[PDF_PAGE:2]]\n"
        "الجريدة الرسمية - المملكة المغربية\n"
        "المادة 2\n"
        "نص المادة الثانية.\n"
        "- 2 -\n\n"
        "[[PDF_PAGE:3]]\n"
        "الجريدة الرسمية - المملكة المغربية\n"
        "المادة 3\n"
        "نص المادة الثالثة.\n"
        "- 3 -"
    )
    doc = preprocess_document(raw, source_file="headers.pdf")

    kinds = {a.kind for a in doc.detected_artifacts}
    assert "repeated_header" in kinds
    assert "page_number" in kinds
    # Uncertain content must NOT be deleted automatically
    for page in doc.pages:
        assert "الجريدة الرسمية - المملكة المغربية" in page.normalized_text
        assert "الجريدة الرسمية - المملكة المغربية" in page.original_text


def test_arabic_and_latin_lettered_list_items_survive_preprocessing() -> None:
    raw = (
        "[[PDF_PAGE:1]]\n"
        "المادة 1\n"
        "تطبق المقتضيات التالية على جميع العقود المبرمة داخل التراب الوطني\n"
        "أ - العقود الفردية للشغل.\n"
        "ب - الاتفاقيات الجماعية.\n"
        "أولا: الأحكام العامة.\n"
        "a) Dispositions générales.\n"
    )
    doc = preprocess_document(raw, source_file="lists.pdf")
    lines = doc.pages[0].normalized_text.splitlines()

    assert "أ - العقود الفردية للشغل." in lines
    assert "ب - الاتفاقيات الجماعية." in lines
    assert "أولا: الأحكام العامة." in lines
    assert "a) Dispositions générales." in lines


def test_unpunctuated_subheadings_survive_preprocessing() -> None:
    raw = (
        "[[PDF_PAGE:1]]\n"
        "المادة 1\n"
        "يجب على المشغل التصريح بالأجراء لدى الصندوق الوطني للضمان الاجتماعي\n"
        "أحكام خاصة بالتأمين\n"
        "تسري هذه المقتضيات فورا.\n"
    )
    doc = preprocess_document(raw, source_file="subheadings.pdf")
    lines = doc.pages[0].normalized_text.splitlines()

    assert "أحكام خاصة بالتأمين" in lines
    assert not any("أحكام خاصة بالتأمين تسري" in ln for ln in lines)


def test_three_or_more_wrapped_lines_are_joined_with_source_provenance() -> None:
    raw = (
        "[[PDF_PAGE:1]]\n"
        "المادة 2\n"
        "يجب على كل مؤسسة ائتمان معتمدة في المملكة المغربية أن تحتفظ بسجلاتها\n"
        "المحاسبية والوثائق التبريرية المتعلقة بجميع العمليات المالية المنجزة\n"
        "خلال العشر سنوات الأخيرة وذلك طبقا للنصوص التشريعية والتنظيمية الجاري\n"
        "بها العمل.\n"
    )
    doc = preprocess_document(raw, source_file="three_wraps.pdf")
    page = doc.pages[0]

    joined = [nl for nl in page.normalized_lines if "بها العمل." in nl.text]
    assert len(joined) == 1
    assert "المحاسبية والوثائق التبريرية" in joined[0].text
    assert "خلال العشر سنوات الأخيرة" in joined[0].text
    assert joined[0].source_lines == (2, 3, 4, 5)


def test_ocr_provenance_across_joined_lines_and_collapsed_blanks() -> None:
    raw = (
        "[[PDF_PAGE:1]]\n"
        "فقرة تمهيدية أولى.\n"
        "\n\n\n"
        "يجب على المشغل الالتزام بجميع الشروط القانونية \ufffd المتعلقة بالسلامة\n"
        "والصحة المهنية داخل أماكن العمل طبقا للمعايير المعمول بها\n"
        "في التشريع الوطني abcعربي.\n"
    )
    doc = preprocess_document(raw, source_file="ocr_multi.pdf")
    page = doc.pages[0]

    assert page.normalized_text == "\n".join(nl.text for nl in page.normalized_lines)
    assert len(page.normalized_lines) == 3  # line 1, collapsed blank line, joined line
    nl = page.normalized_lines[2]
    assert nl.source_lines == (5, 6, 7)
    assert len(nl.ocr_flags) == 2
    assert {f.line_number for f in nl.ocr_flags} == {5, 7}
    assert {f.reason for f in nl.ocr_flags} == {
        "replacement_character",
        "mixed_arabic_latin_token",
    }


def test_adversarial_soft_wrap_boundaries_and_page_breaks() -> None:
    raw = (
        "[[PDF_PAGE:1]]\n"
        "المادة 1\n"
        "فقرة قصيرة تستمر\n"
        "في السطر الموالي.\n"
        "يراعى ما يلي:\n"
        "1. الالتزام الأول.\n"
        "2) الالتزام الثاني.\n"
        "جملة طويلة تنتهي عند نهاية الصفحة الأولى دون نقطة ختامية\n\n"
        "[[PDF_PAGE:2]]\n"
        "وتكمل الجملة في الصفحة الثانية."
    )
    doc = preprocess_document(raw, source_file="adversarial_wraps.pdf")
    p1_lines = doc.pages[0].normalized_text.splitlines()
    p2_lines = doc.pages[1].normalized_text.splitlines()

    # Short line (< 45 chars) without punctuation is conservatively kept separate
    assert "فقرة قصيرة تستمر" in p1_lines
    assert "في السطر الموالي." in p1_lines
    # Colon and numbered items are never merged
    assert "يراعى ما يلي:" in p1_lines
    assert "1. الالتزام الأول." in p1_lines
    assert "2) الالتزام الثاني." in p1_lines
    # Page boundary is never crossed
    assert p1_lines[-1] == "جملة طويلة تنتهي عند نهاية الصفحة الأولى دون نقطة ختامية"
    assert p2_lines[0] == "وتكمل الجملة في الصفحة الثانية."


def test_arabic_conjunction_with_roman_numerals_not_flagged_as_ocr() -> None:
    raw = (
        "[[PDF_PAGE:1]]\n"
        "تطبق أحكام الأقسام II وIV وV وVI وVII وVIII من هذا القانون.\n"
        "نص مشوه abcعربي في السطر الموالي.\n"
    )
    doc = preprocess_document(raw, source_file="roman_numerals.pdf")

    assert len(doc.ocr_flags) == 1
    assert doc.ocr_flags[0].line_number == 2
    assert doc.ocr_flags[0].reason == "mixed_arabic_latin_token"



