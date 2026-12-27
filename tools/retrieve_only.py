"""Command-line tool for interactive retrieval-only testing of the production Moroccan Legal RAG system.

This tool bypasses ALL LLM components (LangGraph, Groq, query analysis, document grading,
answer generation) and uses only the production HybridRetriever with:
  - E5-small dense embeddings
  - Arabic BM25 sparse retrieval
  - RRF fusion
  - miniReranker_arabic_v1 reranking
  - Provision context expansion

It never calls Groq, never invokes LangGraph, and never generates answers.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src.*` imports work regardless
# of the cwd when the script is invoked.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import get_settings
from src.rag.retriever import HybridRetriever, RetrievedChunk


def format_retrieved_chunk(chunk: RetrievedChunk, rank: int, expanded: bool = False) -> str:
    """Format a retrieved chunk for display, distinguishing initial vs expanded context."""
    separator = "─" * 80
    header = f"Rank {rank}" + (" (EXPANDED CONTEXT)" if expanded else "")

    lines = [
        separator,
        header,
        f"  law_name_ar: {chunk.law_name_ar}",
        f"  article_number: {chunk.article_number}",
        f"  citation_label: {chunk.citation_label}",
        f"  provision_scope: {chunk.provision_scope}",
        f"  pages: {list(chunk.pages)}",
        f"  chunk_id: {chunk.chunk_id}",
        f"  document_id: {chunk.document_id}",
        f"  source_file: {chunk.source_file}",
        f"  retrieval_score (RRF): {chunk.retrieval_score:.4f}",
        f"  rerank_score (FlashRank): {chunk.rerank_score:.4f}" if chunk.rerank_score is not None else "  rerank_score: None",
        f"  text snippet: {chunk.text[:180].strip()}{'...' if len(chunk.text) > 180 else ''}",
    ]
    if expanded:
        lines.append(f"  ← expanded from initial retrieval rank {rank - 5} (approx)")
    lines.append(separator)
    return "\n".join(lines)


def main() -> None:
    """Run the interactive retrieval-only console."""
    try:
        settings = get_settings()
    except Exception as exc:
        print(f"❌ Failed to load settings: {exc}")
        print("Ensure .env is configured with Qdrant connection details.")
        sys.exit(1)

    try:
        retriever = HybridRetriever(settings=settings)
    except Exception as exc:
        print(f"❌ Failed to initialise HybridRetriever: {exc}")
        print("Check that Qdrant is running at {settings.qdrant_url} "
              "and the collection '{settings.qdrant_collection}' exists.")
        sys.exit(1)

    print("=" * 80)
    print("Moroccan Legal RAG — Retrieval-Only Console")
    print("=" * 80)
    print("⚡ Using production HybridRetriever (no LLM, no Groq)")
    print(f"📁 Collection: {retriever.settings.qdrant_collection}")
    print(f"🔍 Embeddings: {retriever.settings.hf_embedding_model} (dim {retriever.settings.hf_embedding_dim})")
    print(f"📊 Retrieval: RRF + FlashRank rerank (top-{retriever.settings.rerank_top_k})")
    print("=" * 80)
    print("Enter a legal question (or Ctrl+C to quit).")
    print("Supported languages: Arabic, French, English, Darija — questions are NOT translated.")
    print()

    while True:
        try:
            question = input("❓ Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not question:
            print("❓ Please enter a non-empty question.")
            continue

        try:
            # --- retrieval (no LLM, no LangGraph, no Groq) ---
            chunks = retriever.retrieve(question)

            if not chunks:
                print("🔍 No relevant provision retrieved. Try rephrasing or "
                      "checking the question language.")
                print()
                continue

            # --- display initial retrieval results ---
            print("📥 Initial retrieval results (top-K):")
            for i, chunk in enumerate(chunks[:10], start=1):
                print(format_retrieved_chunk(chunk, rank=i, expanded=False))

            # --- provision context expansion ---
            try:
                expanded = retriever.expand_provision_context(chunks)
                # Distinguish initial chunks from newly added ones
                initial_ids = {c.chunk_id for c in chunks}
                print("📦 Expanded provision context (+neighbouring chunks):")
                for i, chunk in enumerate(expanded, start=1):
                    is_initial = chunk.chunk_id in initial_ids
                    print(format_retrieved_chunk(chunk, rank=i, expanded=not is_initial))
                # Remove duplicates from the expanded display (initial + expanded may overlap)
                seen_ids: set[str] = set()
                print("\n📋 Combined unique chunks (initial + expansion):")
                for chunk in expanded:
                    dedup_key = chunk.chunk_id or f"{chunk.source_file}:{chunk.chunk_part}"
                    if dedup_key in seen_ids:
                        continue
                    seen_ids.add(dedup_key)
                    print(format_retrieved_chunk(chunk, rank=len(seen_ids), expanded=False))
            except Exception as exc:
                print(f"⚠️  Provision context expansion failed: {exc}")
                print("   Initial retrieval results are still available above.")

            print(f"\n✅ Retrieved {len(chunks)} initial chunk(s), "
                  f"{len(expanded) if 'expanded' in dir() else 0} after expansion.")
            print()

        except Exception as exc:
            print(f"❌ Retrieval error: {exc}")
            print("   This may be a Qdrant connectivity issue or a configuration problem.")
            print()


if __name__ == "__main__":
    main()
