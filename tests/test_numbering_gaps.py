from src.ingestion.heading_numbers import normalize_numbered_headings


def test_large_numbering_jump_is_not_auto_corrected_as_glue() -> None:
    content = "[[PDF_PAGE:79]]\nالمادة 62358\nالمادة 359\n"
    normalized = normalize_numbered_headings(content)
    assert "المادة 62358" in normalized
    assert "المادة 358" not in normalized


def test_legitimate_large_gap_remains_original() -> None:
    content = "[[PDF_PAGE:43]]\nالمادة 231\nنص المادة.\nالمادة 233\nنص المادة.\n"
    normalized = normalize_numbered_headings(content)
    assert "المادة 231" in normalized
    assert "المادة 233" in normalized
