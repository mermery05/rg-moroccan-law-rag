"""Day 1 ingestion CLI: Blob -> Document Intelligence -> Arabic chunks -> Qdrant."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models

from src.catalog import resolve_law
from src.config import Settings, get_settings
from src.embeddings import DenseEmbedder, SparseEmbedder
from src.ingestion.arabic_parser import ArabicDocumentParser
from src.ingestion.blob_loader import BlobInfo, BlobLoader
from src.ingestion.legal_chunker import LegalChunk, chunk_document
from src.vectorstore import (
    DENSE_VECTOR,
    SPARSE_VECTOR,
    create_qdrant_client,
    ensure_collection,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IngestStats:
    documents: int
    chunks: int
    indexed: int


def chunk_id(chunk: LegalChunk) -> str:
    key = "|".join(
        (
            chunk.source_file,
            chunk.law_name_ar,
            chunk.article_number,
            chunk.chapter or "",
            str(chunk.chunk_part),
        )
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _safe_stem(source_file: str) -> str:
    safe = re.sub(r"[^\w\u0600-\u06ff.-]+", "_", Path(source_file).stem)[:80]
    digest = hashlib.sha1(source_file.encode("utf-8")).hexdigest()[:8]
    return f"{safe}-{digest}"


class IngestionPipeline:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._loader = BlobLoader(settings)
        self._parser = ArabicDocumentParser(settings)

    def list_pdfs(self, name_contains: str | None = None) -> list[BlobInfo]:
        return self._loader.list_pdfs(name_contains=name_contains)

    def run(
        self,
        blobs: Sequence[BlobInfo],
        *,
        dry_run: bool = False,
        recreate: bool = False,
        force_parse: bool = False,
    ) -> IngestStats:
        if not blobs:
            return IngestStats(documents=0, chunks=0, indexed=0)

        dense: DenseEmbedder | None = None
        sparse: SparseEmbedder | None = None
        client: QdrantClient | None = None

        if not dry_run:
            dense = DenseEmbedder(self._settings)
            sparse = SparseEmbedder(self._settings)
            client = create_qdrant_client(self._settings)
            self._preflight(dense, sparse, client, recreate=recreate)

        all_chunks: list[LegalChunk] = []
        for blob in blobs:
            law = resolve_law(blob.name)
            pdf_path = self._loader.download(
                blob.name,
                self._settings.raw_dir,
                expected_size=blob.size or None,
            )
            parsed = self._parser.parse_file(
                pdf_path,
                blob.name,
                force=force_parse,
            )
            chunks = chunk_document(
                parsed.content,
                law,
                blob.name,
                max_chars=self._settings.chunk_max_chars,
                min_chars=self._settings.chunk_min_chars,
            )
            self._ensure_unique_chunk_ids(chunks)
            self._write_chunks(chunks)
            all_chunks.extend(chunks)
            logger.info(
                "%s: %d pages -> %d chunks (%s)",
                blob.name,
                parsed.pages,
                len(chunks),
                law.law_name_ar,
            )

        if dry_run:
            logger.info(
                "Dry run complete: %d documents, %d chunks. "
                "Inspect data/chunks/*.jsonl before indexing.",
                len(blobs),
                len(all_chunks),
            )
            return IngestStats(
                documents=len(blobs),
                chunks=len(all_chunks),
                indexed=0,
            )

        if client is None or dense is None or sparse is None:
            raise RuntimeError("Indexing clients were not initialized.")
        if recreate:
            ensure_collection(client, self._settings, recreate=True)

        indexed = self._index_chunks(all_chunks, dense, sparse, client)
        logger.info(
            "Indexed %d chunks from %d documents into Qdrant collection '%s'.",
            indexed,
            len(blobs),
            self._settings.qdrant_collection,
        )
        return IngestStats(
            documents=len(blobs),
            chunks=len(all_chunks),
            indexed=indexed,
        )

    def _preflight(
        self,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        client: QdrantClient,
        *,
        recreate: bool,
    ) -> None:
        """Validate cloud credentials before spending Document Intelligence pages."""
        dense.embed_query("اختبار")
        sparse.embed_query("اختبار")
        client.get_collections()
        if not recreate:
            ensure_collection(client, self._settings, recreate=False)

    def _write_chunks(self, chunks: Sequence[LegalChunk]) -> None:
        if not chunks:
            return
        self._settings.chunks_dir.mkdir(parents=True, exist_ok=True)
        path = self._settings.chunks_dir / f"{_safe_stem(chunks[0].source_file)}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                record = {"id": chunk_id(chunk), **chunk.to_payload()}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _ensure_unique_chunk_ids(chunks: Sequence[LegalChunk]) -> None:
        """Fail loudly instead of silently overwriting a chunk in Qdrant."""
        seen: set[str] = set()
        for chunk in chunks:
            identifier = chunk_id(chunk)
            if identifier in seen:
                raise RuntimeError(
                    f"Duplicate chunk identity for {chunk.law_name_ar} / "
                    f"{chunk.article_number} (chapter={chunk.chapter!r}, "
                    f"part={chunk.chunk_part}). Check the parsed markdown "
                    "before indexing."
                )
            seen.add(identifier)

    def _index_chunks(
        self,
        chunks: Sequence[LegalChunk],
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        client: QdrantClient,
    ) -> int:
        total = len(chunks)
        for start in range(0, total, self._settings.index_batch_size):
            batch = list(chunks[start : start + self._settings.index_batch_size])
            texts = [chunk.text for chunk in batch]
            dense_vectors = dense.embed_documents(texts)
            sparse_vectors = sparse.embed_documents(texts)
            points = [
                models.PointStruct(
                    id=chunk_id(chunk),
                    vector={
                        DENSE_VECTOR: dense_vector,
                        SPARSE_VECTOR: sparse_vector,
                    },
                    payload=chunk.to_payload(),
                )
                for chunk, dense_vector, sparse_vector in zip(
                    batch,
                    dense_vectors,
                    sparse_vectors,
                    strict=True,
                )
            ]
            client.upsert(
                collection_name=self._settings.qdrant_collection,
                points=points,
                wait=True,
            )
            logger.info("Indexed %d/%d chunks.", min(start + len(batch), total), total)
        return total


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.ingestion.indexer",
        description="Ingest official Arabic Moroccan law PDFs into Qdrant.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List PDFs in Azure Blob Storage.")
    list_parser.add_argument("--match", help="Only show blobs containing this text.")

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Download, parse, chunk, and optionally index PDFs.",
    )
    ingest_parser.add_argument("--match", help="Only ingest blobs containing this text.")
    ingest_parser.add_argument("--limit", type=int, help="Ingest at most N PDFs.")
    ingest_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write chunks to data/chunks without Qdrant or embeddings.",
    )
    ingest_parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the Qdrant collection after parsing succeeds.",
    )
    ingest_parser.add_argument(
        "--force-parse",
        action="store_true",
        help="Ignore the local cache and call Document Intelligence again (uses F0 pages).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdout()
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("azure").setLevel(logging.WARNING)
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        pipeline = IngestionPipeline(get_settings())
        blobs = pipeline.list_pdfs(args.match)
        logger.info("Found %d PDF(s).", len(blobs))
        for blob in blobs:
            sys.stdout.write(f"{blob.name}\t{blob.size / 1_048_576:.2f} MB\n")
        return 0

    if args.recreate and args.dry_run:
        parser.error("--recreate cannot be combined with --dry-run.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1.")

    pipeline = IngestionPipeline(get_settings())
    blobs = pipeline.list_pdfs(args.match)
    if args.limit is not None:
        blobs = blobs[: args.limit]
    if not blobs:
        logger.warning("No PDFs matched the selection.")
        return 1

    logger.info(
        "%s %d PDF(s)%s.",
        "Dry-running" if args.dry_run else "Ingesting",
        len(blobs),
        " (Qdrant writes disabled)" if args.dry_run else "",
    )
    pipeline.run(
        blobs,
        dry_run=args.dry_run,
        recreate=args.recreate,
        force_parse=args.force_parse,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
