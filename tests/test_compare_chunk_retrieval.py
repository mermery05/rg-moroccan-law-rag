from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "compare_chunk_retrieval.py"
_SPEC = importlib.util.spec_from_file_location("compare_chunk_retrieval", TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
compare = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = compare
_SPEC.loader.exec_module(compare)


def _document_key(value: str) -> str:
    return compare.normalize_document_identifier(value)


def _expected_key(
    document: str, article: str, scope: str = "main"
) -> tuple[str, str, str]:
    return (
        _document_key(document),
        compare.normalize_article_identifier(article) or "",
        compare.normalize_provision_scope(scope),
    )


def _chunk(
    chunk_id: str,
    document: str,
    article: str | None,
    scope: str = "main",
) -> compare.ChunkRecord:
    return compare.ChunkRecord(
        collection=compare.QALAM_COLLECTION,
        chunk_id=chunk_id,
        text=f"text for {chunk_id}",
        document_key=_document_key(document),
        source_file=document,
        law_name_ar=None,
        article_number=article,
        article_key=compare.normalize_article_identifier(article),
        provision_scope=compare.normalize_provision_scope(scope),
        page_start=1,
        page_end=1,
        pages=(1,),
        chapter=None,
    )


def test_cosine_similarity_ranking() -> None:
    vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.9, 0.1],
        ]
    )

    ranked = compare.rank_by_cosine([1.0, 0.0], vectors, k=3)

    assert [index for index, _ in ranked] == [0, 2, 1]
    assert ranked[0][1] > ranked[1][1] > ranked[2][1]


def test_article_identifier_matching() -> None:
    normalize = compare.normalize_article_identifier

    assert normalize("المادة 1") == normalize("1") == "1"
    assert normalize("المادة ١٢") == "12"
    assert normalize("المادة 1 مكرر") == "1 مكرر"
    assert normalize("1 (مكرر)") == "1 مكرر"
    assert normalize("1 bis") == "1 مكرر"
    assert normalize("Article 1 BIS") == "1 مكرر"
    assert normalize("المادة 1-2") == "1-2"
    assert normalize("المادة 1") != normalize("المادة 1 مكرر")


def test_multiple_expected_sources_and_duplicate_provision() -> None:
    first = _chunk("a1-part-1", "Loi-09-08-Ar.pdf", "1")
    first_duplicate = _chunk("a1-part-2", "Loi-09-08-Ar.pdf", "1")
    second = _chunk("a2", "Loi-09-08-Ar.pdf", "2")
    expected = [
        _expected_key("Loi-09-08-Ar.pdf", "1"),
        _expected_key("Loi-09-08-Ar.pdf", "2"),
    ]

    metrics = compare.compute_metrics(
        [(0.9, first), (0.8, first_duplicate), (0.7, second)], expected
    )

    assert metrics is not None
    assert metrics["recall@5"] == 1.0
    assert metrics["unique_relevant@5"] == 2.0
    assert metrics["mrr@5"] == 1.0


def test_duplicate_chunks_do_not_inflate_recall() -> None:
    first = _chunk("a1-part-1", "Loi-09-08-Ar.pdf", "1")
    first_duplicate = _chunk("a1-part-2", "Loi-09-08-Ar.pdf", "1")
    first_again = _chunk("a1-part-3", "Loi-09-08-Ar.pdf", "1")
    expected = [
        _expected_key("Loi-09-08-Ar.pdf", "1"),
        _expected_key("Loi-09-08-Ar.pdf", "2"),
    ]

    metrics = compare.compute_metrics(
        [(0.9, first), (0.8, first_duplicate), (0.7, first_again)], expected
    )

    assert metrics is not None
    assert metrics["recall@5"] == 0.5
    assert metrics["unique_relevant@5"] == 1.0


def test_document_and_scope_are_not_conflated() -> None:
    other_document = _chunk("other-doc", "code_travail.pdf", "1")
    other_scope = _chunk("other-scope", "Loi-09-08-Ar.pdf", "1", scope="amendment")
    match = _chunk("match", "Loi-09-08-Ar.pdf", "1", scope="main")
    expected = [_expected_key("Loi-09-08-Ar.pdf", "1", "main")]

    metrics = compare.compute_metrics(
        [(0.9, other_document), (0.8, other_scope), (0.7, match)], expected
    )

    assert metrics is not None
    assert metrics["hit@5"] == 1.0
    assert metrics["mrr@5"] == 1.0 / 3.0
    assert metrics["unique_relevant@5"] == 1.0


def test_unlabeled_queries_are_excluded_from_metrics() -> None:
    match = _chunk("a1", "Loi-09-08-Ar.pdf", "1")
    labeled = compare.compute_metrics(
        [(0.9, match)], [_expected_key("Loi-09-08-Ar.pdf", "1")]
    )

    aggregate = compare.aggregate_collection_metrics([labeled, None])

    assert aggregate is not None
    assert aggregate["labeled_queries"] == 1.0
    assert aggregate["hit@5"] == 1.0
    assert compare.aggregate_collection_metrics([None, None]) is None

    unlabeled = compare.QueryRecord(
        query_id="Q-NO-LABEL",
        query="سؤال بدون مصادر متوقعة",
        expected=(),
        raw_expected=(),
    )
    assert unlabeled.labeled is False
