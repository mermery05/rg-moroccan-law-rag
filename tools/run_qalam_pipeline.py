"""Run the complete Qalam-only extraction, profiling, tree, and chunk pipeline.

This driver uses the existing ingestion modules and writes deterministic final
chunk artifacts under ``data/qalam_final_chunks``. It never calls Azure and never
falls back to another extraction backend.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.catalog import LAW_CATALOG, find_law, resolve_law
from src.config import get_settings
from src.ingestion.document_profiler import (
    PROFILE_VERSION,
    DocumentProfile,
    ProfilingError,
    profile_document,
)
from src.ingestion.legal_document_tree import LegalDocumentTree, build_legal_document_tree
from src.ingestion.qalam_extractor import extract_pdf_with_qalam
from src.ingestion.recursive_legal_chunker import (
    CHUNKER_VERSION,
    ChunkConfig,
    chunk_legal_document_tree,
)

logger = logging.getLogger("qalam_pipeline")
EXTRACTION_VERSION = "qalam-v1"
# Earlier Qalam run produced with the pre-regeneration (Azure-era) profile cache.
REFERENCE_QALAM_CHUNK_COUNT = 2219


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _content_hash(text: str) -> str:
    return hashlib.sha256(f"{EXTRACTION_VERSION}\n{text}".encode("utf-8")).hexdigest()[:16]


def _write_json(path: Path, payload: object, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":") if compact else None,
        indent=None if compact else 2,
    )
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def _select_source_pdfs(raw_dir: Path) -> list[Path]:
    pdfs = sorted(path for path in raw_dir.glob("*.pdf") if path.is_file())
    if not pdfs:
        raise SystemExit(f"No PDF files found in {raw_dir}")

    by_law: dict[str, Path] = {}
    unresolved: list[str] = []
    for pdf in pdfs:
        law = find_law(pdf.name)
        if law is None:
            unresolved.append(pdf.name)
            continue
        if law.law_name_ar in by_law:
            raise SystemExit(
                f"Multiple PDFs resolve to '{law.law_name_ar}': "
                f"{by_law[law.law_name_ar].name}, {pdf.name}"
            )
        by_law[law.law_name_ar] = pdf

    if unresolved:
        raise SystemExit(
            "Raw PDFs do not match the official law catalog: " + ", ".join(unresolved)
        )
    missing = [law.law_name_ar for law in LAW_CATALOG if law.law_name_ar not in by_law]
    if missing:
        raise SystemExit("Missing source PDFs for catalog laws: " + ", ".join(missing))
    if len(by_law) != len(LAW_CATALOG):
        raise SystemExit(
            f"Expected exactly {len(LAW_CATALOG)} catalog PDFs, found {len(by_law)}."
        )
    return [by_law[law.law_name_ar] for law in LAW_CATALOG]


def _find_cached_profile(
    cache_dir: Path,
    *,
    source_file: str,
    content_hash: str,
) -> DocumentProfile | None:
    if not cache_dir.exists():
        return None
    for path in sorted(cache_dir.glob("*.profile.json")):
        try:
            profile = DocumentProfile.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if (
            profile.source_file == source_file
            and profile.content_hash == content_hash
            and profile.profile_version == PROFILE_VERSION
        ):
            return profile
    return None


def _profile_document(
    *,
    text: str,
    source_file: str,
    cache_dir: Path,
    force: bool,
    no_llm: bool,
    retries: int,
    max_tokens: int,
) -> DocumentProfile:
    if no_llm:
        cached = _find_cached_profile(
            cache_dir, source_file=source_file, content_hash=_content_hash(text)
        )
        if cached is None:
            raise SystemExit(
                f"No valid cached Qalam profile for '{source_file}' and --no-llm was set."
            )
        return cached

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return profile_document(
                text,
                source_file=source_file,
                cache_dir=cache_dir,
                force=force,
                extraction_version=EXTRACTION_VERSION,
                max_tokens=max_tokens,
            )
        except ProfilingError as exc:
            last_error = exc
            logger.warning(
                "Profiling attempt %s/%s failed for %s: %s",
                attempt,
                retries,
                source_file,
                exc,
            )
            if attempt < retries:
                time.sleep(5 * attempt)
    raise SystemExit(f"Profiling failed for '{source_file}': {last_error}")


def _rejected_nodes(tree: LegalDocumentTree) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for node in tree.nodes:
        if node.validation_status != "rejected":
            continue
        records.append(
            {
                "node_id": node.node_id,
                "node_type": node.node_type,
                "article_number": node.article_number,
                "page": node.page_start,
                "text": node.original_text,
                "warnings": node.warnings,
                "evidence": node.evidence,
            }
        )
    return records


def _uncertain_nodes(tree: LegalDocumentTree) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for node in tree.nodes:
        if node.validation_status != "uncertain":
            continue
        records.append(
            {
                "node_id": node.node_id,
                "node_type": node.node_type,
                "article_number": node.article_number,
                "page": node.page_start,
                "warnings": node.warnings,
            }
        )
    return records


def main() -> int:
    _configure_stdout()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Run the Qalam-only extraction/profiling/tree/chunk pipeline."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=settings.raw_dir,
        help="Directory containing the five official source PDFs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=settings.data_dir / "qalam_final_chunks",
        help="Directory for final canonical/tree/profile/chunk artifacts.",
    )
    parser.add_argument(
        "--profile-cache",
        type=Path,
        default=settings.data_dir / "profiles",
        help="Versioned document-profile cache directory.",
    )
    parser.add_argument(
        "--chunk-max",
        type=int,
        default=settings.chunk_max_chars,
    )
    parser.add_argument("--chunk-overlap", type=int, default=0)
    parser.add_argument(
        "--profile-max-tokens",
        type=int,
        default=800,
        help=(
            "Maximum output tokens for one document-profiling call. "
            "The default fits Groq's 1,000 output-tokens/minute tier."
        ),
    )
    parser.add_argument(
        "--profile-retries",
        type=int,
        default=4,
        help="Number of attempts for a failed profile call.",
    )
    parser.add_argument(
        "--force-profile",
        action="store_true",
        help="Ignore valid cached profiles and call the profiler again.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Fail instead of calling the LLM when no valid profile is cached.",
    )
    args = parser.parse_args()

    raw_dir = args.raw_dir.resolve()
    out_dir = args.out.resolve()
    profile_cache = args.profile_cache.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    profile_cache.mkdir(parents=True, exist_ok=True)

    pdfs = _select_source_pdfs(raw_dir)
    logger.info("Selected %s Qalam source PDFs from %s", len(pdfs), raw_dir)

    config = ChunkConfig(max_chars=args.chunk_max, overlap_chars=args.chunk_overlap)
    documents: list[dict[str, object]] = []
    total_chunks = 0
    all_chunk_ids: set[str] = set()

    for index, pdf in enumerate(pdfs, start=1):
        logger.info("[%s/%s] Qalam extraction: %s", index, len(pdfs), pdf.name)
        extracted = extract_pdf_with_qalam(pdf)
        if extracted.extraction_method != "qalam-native":
            raise SystemExit(
                f"Unexpected extraction method for '{pdf.name}': "
                f"{extracted.extraction_method}"
            )
        if extracted.pdf_sha256 != _sha256(pdf):
            raise SystemExit(f"PDF hash mismatch after extraction: {pdf.name}")

        logger.info("[%s/%s] Profiling: %s", index, len(pdfs), pdf.name)
        profile = _profile_document(
            text=extracted.text,
            source_file=extracted.source_file,
            cache_dir=profile_cache,
            force=args.force_profile,
            no_llm=args.no_llm,
            retries=args.profile_retries,
            max_tokens=args.profile_max_tokens,
        )

        logger.info("[%s/%s] Building validated tree: %s", index, len(pdfs), pdf.name)
        tree = build_legal_document_tree(extracted, profile=profile)

        logger.info("[%s/%s] Recursive legal chunking: %s", index, len(pdfs), pdf.name)
        chunks = chunk_legal_document_tree(tree, config)
        if not chunks:
            raise SystemExit(f"Chunking produced no chunks for '{pdf.name}'.")

        duplicate_ids: set[str] = set()
        seen: set[str] = set()
        for chunk in chunks:
            if chunk.chunk_id in seen:
                duplicate_ids.add(chunk.chunk_id)
            seen.add(chunk.chunk_id)
        if duplicate_ids:
            raise SystemExit(
                f"Duplicate chunk IDs for '{pdf.name}': {sorted(duplicate_ids)[:5]}"
            )
        overlap = all_chunk_ids.intersection(seen)
        if overlap:
            raise SystemExit(f"Chunk IDs collide across documents: {sorted(overlap)[:5]}")
        all_chunk_ids.update(seen)

        law = resolve_law(extracted.source_file)
        base = pdf.stem
        _write_text(
            out_dir / f"{base}.canonical.json",
            extracted.model_dump_json(indent=2, ensure_ascii=False),
        )
        _write_text(
            out_dir / f"{base}.tree.json",
            tree.model_dump_json(indent=2, ensure_ascii=False),
        )
        _write_json(
            out_dir / f"{base}.profile.json",
            profile.model_dump(mode="json"),
        )
        _write_json(
            out_dir / f"{base}.chunks.json",
            [chunk.model_dump(mode="json") for chunk in chunks],
        )

        summary = {
            "source_file": extracted.source_file,
            "law_name_ar": law.law_name_ar,
            "law_name_fr": law.law_name_fr,
            "pdf_sha256": extracted.pdf_sha256,
            "page_count": extracted.page_count,
            "blocks": sum(len(page.blocks) for page in extracted.pages),
            "native_text_chars": sum(page.native_text_chars for page in extracted.pages),
            "extraction_backend": extracted.extraction_method,
            "profile_file": f"{base}.profile.json",
            "profile_version": profile.profile_version,
            "profile_content_hash": profile.content_hash,
            "profile_sample_pages": profile.sample_pages_used,
            "hierarchy_levels": [level.level_name for level in profile.hierarchy_levels],
            "tree_nodes": len(tree.nodes),
            "article_nodes": sum(node.node_type == "article_heading" for node in tree.nodes),
            "hierarchy_nodes": sum(
                node.node_type == "hierarchy_heading" for node in tree.nodes
            ),
            "uncertain_nodes": sum(
                node.validation_status == "uncertain" for node in tree.nodes
            ),
            "rejected_nodes": sum(
                node.validation_status == "rejected" for node in tree.nodes
            ),
            "chunk_count": len(chunks),
            "chunk_methods": {
                method: sum(chunk.chunk_method == method for chunk in chunks)
                for method in sorted({chunk.chunk_method for chunk in chunks})
            },
            "chunk_scopes": {
                scope: sum(chunk.provision_scope == scope for chunk in chunks)
                for scope in sorted({chunk.provision_scope for chunk in chunks})
            },
            "extraction_warnings": extracted.warnings,
            "parser_warnings": tree.extraction_warnings,
        }
        _write_json(out_dir / f"{base}.summary.json", summary)

        total_chunks += len(chunks)
        documents.append(
            {
                **summary,
                "rejected_regions": _rejected_nodes(tree),
                "uncertain_regions": _uncertain_nodes(tree),
            }
        )
        logger.info(
            "[%s/%s] %s: %s chunks (%s total)",
            index,
            len(pdfs),
            pdf.name,
            len(chunks),
            total_chunks,
        )

    manifest = {
        "corpus": "qalam-only",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "qalam_version": importlib.metadata.version("qalam"),
        "extraction_method": "qalam-native",
        "extraction_version": EXTRACTION_VERSION,
        "profile_version": PROFILE_VERSION,
        "chunker_version": CHUNKER_VERSION,
        "chunk_config": {
            "max_chars": args.chunk_max,
            "overlap_chars": args.chunk_overlap,
        },
        "source_pdf_count": len(documents),
        "documents": documents,
        "total_chunks": total_chunks,
        "unique_chunk_ids": len(all_chunk_ids),
        "duplicate_chunk_ids": total_chunks - len(all_chunk_ids),
        "count_reconciliation": {
            "reference_chunk_count": REFERENCE_QALAM_CHUNK_COUNT,
            "final_chunk_count": total_chunks,
            "difference": total_chunks - REFERENCE_QALAM_CHUNK_COUNT,
            "reference": (
                "Earlier Qalam run generated with the stale Azure-era profile cache."
            ),
            "note": (
                "Differences come from regenerated Qalam profiles and profile "
                "interpretation fixes; inspect per-document counts and "
                "uncertain_regions. No chunk is dropped after generation."
            ),
        },
        "output_dir": str(out_dir),
    }
    _write_json(out_dir / "manifest.json", manifest)
    logger.info(
        "Qalam pipeline complete: %s documents, %s chunks, manifest=%s",
        len(documents),
        total_chunks,
        out_dir / "manifest.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
