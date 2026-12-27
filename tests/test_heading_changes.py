from src.ingestion.heading_numbers import analyze_heading_changes


def test_commerce_page9_heading_changes_require_page_evidence() -> None:
    content = "[[PDF_PAGE:9]]\nالمادة 3011\n# المادة 1130\n## المادة 1432\nالمادة 31\n"
    evidence = {
        9: [
            "المادة 30",
            "المادة 31",
            "المادة 32",
            "المادة 33",
            "المادة 34",
            "المادة 35",
        ]
    }

    changes = analyze_heading_changes(content, evidence)
    by_number = {change.original_number: change for change in changes}

    assert by_number["3011"].proposed_number == "30"
    assert by_number["3011"].status == "confirmed"
    assert by_number["1130"].proposed_number == "30"
    assert by_number["1432"].proposed_number == "32"
    assert by_number["31"].status == "uncertain"


def test_commerce795_same_page_footnote_is_confirmed() -> None:
    content = "[[PDF_PAGE:173]]\nالمادة 795111\n"
    evidence = {173: ["تعوض على التوالي أرقام المواد 733 و734 و735 و736 بالأرقام 795 و796 و797 و798"]}

    changes = analyze_heading_changes(content, evidence)
    change = changes[0]

    assert change.original_text == "المادة 795111"
    assert change.original_number == "795111"
    assert change.proposed_number == "795"
    assert change.status == "confirmed"
    assert change.page == 173


def test_unverified_suspicious_number_is_uncertain_and_not_corrected() -> None:
    content = "[[PDF_PAGE:82]]\nالمادة 37470\nالمادة 375\n"

    changes = analyze_heading_changes(content)

    suspicious = next(change for change in changes if change.original_number == "37470")
    assert suspicious.status == "uncertain"
    assert suspicious.proposed_number is None
    assert suspicious.reason == "No sufficient PDF evidence; retain original text"
