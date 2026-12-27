"""Read-only local PyMuPDF extraction and legal document-tree inspector."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.local_pdf_extractor import extract_pdf_with_pymupdf
from src.ingestion.qalam_extractor import extract_pdf_with_qalam
from src.ingestion.legal_document_tree import build_legal_document_tree
from src.ingestion.document_profiler import DocumentProfile, profile_document
from src.ingestion.recursive_legal_chunker import ChunkConfig, chunk_legal_document_tree


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("qalam", "pymupdf"), default="qalam")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--chunks", action="store_true", help="Write deterministic recursive legal chunks")
    parser.add_argument("--chunk-max", type=int, default=1600)
    parser.add_argument("--chunk-overlap", type=int, default=0)
    parser.add_argument("--profile-llm", action="store_true", help="Call the existing Groq document profiler")
    parser.add_argument("--force-profile", action="store_true")
    args = parser.parse_args()

    if not args.pdf.exists():
        raise SystemExit(f"PDF not found: {args.pdf}")

    args.out.mkdir(parents=True, exist_ok=True)
    base = args.pdf.stem
    extracted = (
        extract_pdf_with_qalam(args.pdf)
        if args.backend == "qalam"
        else extract_pdf_with_pymupdf(args.pdf)
    )
    profile = None
    if args.profile:
        if not args.profile.exists():
            raise SystemExit(f"Profile not found: {args.profile}")
        profile = DocumentProfile.model_validate_json(args.profile.read_text(encoding="utf-8"))
    elif args.profile_llm:
        profile_cache = args.out / "profiles"
        profile_cache.mkdir(parents=True, exist_ok=True)
        profile = profile_document(
            extracted.text,
            source_file=extracted.source_file,
            cache_dir=profile_cache,
            force=args.force_profile,
            extraction_version=f"{args.backend}-v1",
        )
        (args.out / f"{base}.profile.json").write_text(
            profile.model_dump_json(indent=2, ensure_ascii=False), encoding="utf-8"
        )
    else:
        expected_hash = hashlib.sha256(f"{args.backend}-v1\n{extracted.text}".encode("utf-8")).hexdigest()[:16]
        cache_dirs = (args.out / "profiles", PROJECT_ROOT / "data" / "profiles")
        for cache_dir in cache_dirs:
            if not cache_dir.exists():
                continue
            for profile_path in sorted(cache_dir.glob("*.profile.json")):
                try:
                    candidate = DocumentProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if candidate.source_file == extracted.source_file and candidate.content_hash == expected_hash:
                    profile = candidate
                    break
            if profile:
                break

    if profile is None:
        raise SystemExit(
            "No valid document profile found. Pass --profile / cached profile or use --profile-llm. "
            "Generic fallback profiles are intentionally disabled."
        )
    tree = build_legal_document_tree(extracted, profile=profile)

    (args.out / f"{base}.canonical.json").write_text(
        extracted.model_dump_json(indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out / f"{base}.tree.json").write_text(
        tree.model_dump_json(indent=2, ensure_ascii=False), encoding="utf-8"
    )

    chunk_count = 0
    if args.chunks:
        chunks = chunk_legal_document_tree(
            tree,
            ChunkConfig(max_chars=args.chunk_max, overlap_chars=args.chunk_overlap),
        )
        (args.out / f"{base}.chunks.json").write_text(
            json.dumps([chunk.model_dump(mode="json") for chunk in chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        chunk_count = len(chunks)

    summary = {
        "source_file": extracted.source_file,
        "pdf_sha256": extracted.pdf_sha256,
        "page_count": extracted.page_count,
        "blocks": sum(len(p.blocks) for p in extracted.pages),
        "native_text_chars": sum(p.native_text_chars for p in extracted.pages),
        "warnings": extracted.warnings,
        "tree_nodes": len(tree.nodes),
        "uncertain_nodes": sum(n.validation_status == "uncertain" for n in tree.nodes),
        "rejected_nodes": sum(n.validation_status == "rejected" for n in tree.nodes),
        "article_nodes": sum(n.node_type == "article_heading" for n in tree.nodes),
        "hierarchy_nodes": sum(n.node_type == "hierarchy_heading" for n in tree.nodes),
        "extraction_backend": extracted.extraction_method,
        "chunk_count": chunk_count,
    }
    (args.out / f"{base}.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
