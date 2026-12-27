from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import models

from src.config import Settings
from src.embeddings import DenseEmbedder
from src.ingestion.document_profiler import DocumentProfile
from src.ingestion.qalam_indexer import (
    IndexingError,
    QalamCorpusProvenance,
    _payload,
    _point_id,
    load_final_chunks,
)
from src.ingestion.recursive_legal_chunker import LegalChunk
from src.ingestion.structural_validator import validate_structure
from src.ingestion.text_preprocessor import preprocess_document


def _profile(*, hierarchy_levels: list[dict] | None = None) -> DocumentProfile:
    return DocumentProfile(
        document_type="law",
        language="ar",
        hierarchy_levels=hierarchy_levels or [],
        article_heading_patterns=[
            {
                "pattern_name": "label-first",
                "description": "Article heading",
                "format_style": "label_first",
                "examples": [{"page": 1, "example": "المادة 1"}],
                "status": "observed",
            }
        ],
        paragraph_and_list_patterns=[],
        front_matter_patterns=[],
        annex_patterns=[],
        repeated_artifacts=[],
        special_cases_and_uncertainties=[],
        source_file="test.pdf",
        content_hash="test",
        sample_pages_used=[1],
        created_at="2026-12-11T00:00:00+00:00",
    )


def test_article_label_in_hierarchy_does_not_consume_article_headings() -> None:
    content = "[[PDF_PAGE:1]]\nالمادة 1\nنص المادة الأولى.\n"
    profile = _profile(
        hierarchy_levels=[
            {
                "level_name": "المادة",
                "canonical_level": "other",
                "aliases": ["المادة"],
                "rank": 1,
                "examples": [{"page": 1, "example": "المادة 1"}],
                "status": "observed",
            }
        ]
    )

    report = validate_structure(preprocess_document(content), profile)

    articles = [
        candidate
        for candidate in report.confirmed
        if candidate.kind == "article_heading" and candidate.article_number == "1"
    ]
    hierarchy = [
        candidate
        for candidate in report.confirmed
        if candidate.kind == "hierarchy_heading"
        and candidate.original_text.strip() == "المادة 1"
    ]
    assert articles
    assert not hierarchy


def test_qalam_article_filter_accepts_bare_and_prefixed_values() -> None:
    from src.rag.retriever import HybridRetriever

    query_filter = HybridRetriever._build_filter(None, "5")
    assert query_filter is not None
    article_filter = query_filter.must[0]
    values = {
        condition.match.value
        for condition in article_filter.should
        if isinstance(condition, models.FieldCondition)
    }
    assert values == {"5", "المادة 5", "الفصل 5"}


def test_dense_embedder_applies_e5_prefixes_once(monkeypatch) -> None:
    captured: list[list[str]] = []

    class FakeTextEmbedding:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def embed(self, texts: list[str], batch_size: int) -> list[np.ndarray]:
            captured.append(list(texts))
            return [np.ones(384, dtype=np.float32) for _ in texts]

    monkeypatch.setattr("src.embeddings.TextEmbedding", FakeTextEmbedding)
    monkeypatch.setattr(
        "src.embeddings._ensure_dense_model_registered", lambda *args: None
    )
    settings = SimpleNamespace(
        hf_embedding_model="intfloat/multilingual-e5-small",
        hf_embedding_dim=384,
        hf_embedding_batch_size=2,
        cache_dir=Path("data/.cache"),
    )
    embedder = DenseEmbedder(settings)  # type: ignore[arg-type]

    embedder.embed_documents(["المادة 5", "نص"])
    embedder.embed_query("ما هي المدة؟")

    assert captured[0] == ["passage: المادة 5", "passage: نص"]
    assert captured[1] == ["query: ما هي المدة؟"]


def test_default_qalam_embedding_configuration() -> None:
    fields = Settings.model_fields
    assert fields["hf_embedding_model"].default == "intfloat/multilingual-e5-small"
    assert fields["hf_embedding_dim"].default == 384
    assert (
        fields["qdrant_collection"].default == "moroccan_law_qalam_e5_small_v1"
    )


def _chunk_row(chunk_id: str, *, text: str = "نص المادة") -> dict:
    return {
        "chunk_id": chunk_id,
        "source_file": "law.pdf",
        "source_pdf_sha256": "a" * 64,
        "text": text,
        "article_number": "1",
        "parent_hierarchy": [],
        "document_id": "a" * 64,
        "law_name_ar": "مدونة التجارة",
        "law_name_fr": "Code de Commerce",
        "chapter": None,
        "chunk_part": 1,
        "chunk_total": 1,
        "provision_scope": "main",
        "amending_law": None,
        "amending_article": None,
        "target_law": None,
        "target_article": None,
        "page_start": 1,
        "page_end": 1,
        "source_start": 0,
        "source_end": 8,
        "pages": [1],
        "language": "ar",
        "is_official_source": True,
        "parent_node_id": "node-1",
        "chunk_method": "article_or_unit",
    }


def _write_manifest(chunks_dir: Path, total_chunks: int) -> None:
    manifest = {
        "corpus": "qalam-only",
        "documents": [
            {
                "source_file": "law.pdf",
                "pdf_sha256": "a" * 64,
            }
        ],
        "total_chunks": total_chunks,
    }
    (chunks_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def test_load_final_chunks_rejects_duplicate_chunk_ids(tmp_path: Path) -> None:
    chunk_id = "11111111-1111-5111-8111-111111111111"
    _write_manifest(tmp_path, total_chunks=2)
    (tmp_path / "law.chunks.json").write_text(
        json.dumps([_chunk_row(chunk_id), _chunk_row(chunk_id)]),
        encoding="utf-8",
    )

    with pytest.raises(IndexingError, match="Duplicate final chunk ID"):
        load_final_chunks(tmp_path)


def test_payload_preserves_full_qalam_provenance() -> None:
    chunk = LegalChunk.model_validate(_chunk_row("22222222-2222-5222-8222-222222222222"))
    provenance = QalamCorpusProvenance(
        extraction_method="qalam-native",
        extraction_version="qalam-v1",
        qalam_version="0.1.3",
        chunker_version="1.0.0",
        profile_version="1.0.0",
        profiles_by_source={
            "law.pdf": {"profile_content_hash": "abcdef0123456789"}
        },
    )
    payload = _payload(chunk, provenance)

    assert payload["chunk_id"] == chunk.chunk_id
    assert payload["text"] == chunk.text
    assert payload["source_pdf_sha256"] == "a" * 64
    assert payload["document_id"] == "a" * 64
    assert payload["parent_node_id"] == "node-1"
    assert payload["chunk_method"] == "article_or_unit"
    assert payload["pages"] == [1]
    assert payload["provision_scope"] == "main"
    assert payload["extraction_method"] == "qalam-native"
    assert payload["extraction_version"] == "qalam-v1"
    assert payload["qalam_version"] == "0.1.3"
    assert payload["profile_content_hash"] == "abcdef0123456789"
    assert _point_id(chunk.chunk_id) == chunk.chunk_id
