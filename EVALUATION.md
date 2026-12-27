# Evaluation Summary

This file is the single narrative summary of the repository's evaluation
results. The machine-readable reports live in [`evaluation/`](evaluation):

- [`concept_registry_evaluation.json`](evaluation/concept_registry_evaluation.json)
- [`concept_graph_evaluation.json`](evaluation/concept_graph_evaluation.json)
- [`live_rag_evaluation.json`](evaluation/live_rag_evaluation.json)

Snapshot date: **2026-12-27**. The corpus is the five-law collection
`moroccan_law_qalam_e5_small_v1` (see [`src/catalog.py`](src/catalog.py)).

## Evaluation setup

| Component | Setting |
| --- | --- |
| Dense embeddings | `intfloat/multilingual-e5-small` (384 dimensions, local FastEmbed ONNX) |
| Retrieval | Qdrant dense + sparse prefetch with RRF, then FlashRank `miniReranker_arabic_v1` rerank |
| Retrieval limits | prefetch 24, retrieval top-k 10, rerank top-5 seeds |
| Context budget | `RAG_CONTEXT_MAX_CHUNKS=5` |
| Generation model | Groq `qwen/qwen3.8-27b` |
| Live evaluation pacing | 7,000 input tokens/minute, 61-second sliding window |

Datasets:

- **Vocabulary:** 30 multilingual vocabulary/phrase queries
  (`evaluation/retrieval_vocabulary_queries.jsonl`, `V001`–`V030`).
- **Natural:** 31 natural-language scenario queries
  (`evaluation/retrieval_natural_queries.jsonl`, `N001`–`N031`).
- **Live subset:** three in-corpus queries (`N031`, `V026`, `N025`) plus one
  outside-corpus control (`LIVE_CONTROL_OUTSIDE`: “Quel est le montant de la
  taxe foncière annuelle au Maroc ?”).
- **Concept assets:** 30-entry concept registry and `concept_graph.v1`
  (30 nodes, 24 explicit provision references, 4 concept edges, 1 approved
  graph edge).

The two offline concept evaluations make **0 LLM calls**. The live evaluation
makes real Groq calls and records provider token usage.

## Offline retrieval results

### Concept registry

The registry evaluation compares the curated natural Arabic query baseline
against appending canonical corpus-attested terms for the 7 approved entries
(23 entries remain candidates; 0 rejected). The approved-only combined results:

| Dataset | Config | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Vocabulary (30) | Baseline | 21/30 | 26/30 | 29/30 | 0.795556 | 0.814616 |
| Vocabulary (30) | + approved registry | 27/30 | 29/30 | 30/30 | 0.930556 | 0.910766 |
| Natural (31) | Baseline | 24/31 | 28/31 | 30/31 | 0.847849 | 0.852202 |
| Natural (31) | + approved registry | 24/31 | 28/31 | 30/31 | 0.847849 | 0.852202 |

No Hit@5 regressions were recorded. On this dataset the registry expansion
improves vocabulary ranking (Hit@5 29→30, MRR +0.135, nDCG@5 +0.09615) and is
neutral on the natural set. The concept registry remains default-off
(`RAG_ENABLE_CONCEPT_REGISTRY=false`).

### Concept graph gate (Graph-lite)

Graph-lite traversal was evaluated on top of the approved-registry baseline
using `tools/evaluate_concept_graph.py`. The baseline and graph-expanded
configurations are identical on both datasets:

| Dataset | Config | Hit@5 | MRR | nDCG@5 |
| --- | --- | ---: | ---: | ---: |
| Vocabulary (30) | Approved registry baseline | 30/30 | 0.930556 | 0.910766 |
| Vocabulary (30) | + Graph-lite traversal | 30/30 | 0.930556 | 0.910766 |
| Natural (31) | Approved registry baseline | 30/31 | 0.847849 | 0.852202 |
| Natural (31) | + Graph-lite traversal | 30/31 | 0.847849 | 0.852202 |

Gate result:

- `passed: true`
- `improved: false`
- `optional_flag_allowed: true`
- `runtime_default: false`
- No Hit@5 regressions and zero MRR delta on both datasets.

Traversal is neutral on these evaluation sets, so Graph-lite remains
default-off (`RAG_ENABLE_CONCEPT_GRAPH=false`) and requires the concept
registry flag when explicitly enabled.

## Live RAG evaluation

Four configurations were compared on the live subset:

1. `baseline` (no experimental flags)
2. `multi_query` (`RAG_ENABLE_MULTI_QUERY=true`)
3. `concept_registry` (`RAG_ENABLE_CONCEPT_REGISTRY=true`)
4. `concept_registry_graph` (`RAG_ENABLE_CONCEPT_REGISTRY=true`,
   `RAG_ENABLE_CONCEPT_GRAPH=true`)

### In-corpus results (3 queries per configuration)

| Config | Seed Hit@5 | Seed MRR | Grounded citation responses | Abstained (no citations) | API failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 3/3 | 0.555555 | 1/3 (0.333333) | 2/3 | 0/3 |
| `multi_query` | 3/3 | 0.555555 | 1/3 (0.333333) | 2/3 | 0/3 |
| `concept_registry` | 3/3 | 0.611111 | 2/3 (0.666667) | 1/3 | 0/3 |
| `concept_registry_graph` | 2/3 | 0.444444 | 2/3 (0.666667) | 1/3 | 0/3 |

- Across all 12 in-corpus runs there were **0 API failures**, **0 HTTP 413
  responses**, and **0 HTTP 429 responses**.
- Grounded-citation counts mean the returned answer had at least one citation
  that passed the citation-grounding check. They do not imply that the answer
  covers every legal element of the question.
- **6 of 12 in-corpus runs fail-closed with `evidence_status=incomplete` and
  no citations** after the generator's verbatim-quote check: `baseline` and
  `multi_query` on `V026` and `N025`; `concept_registry` and
  `concept_registry_graph` on `N025`. These are recorded as abstentions, not
  API errors.
- `concept_registry` improved the live seed ranking for `V026` (MRR
  0.333333→0.5 and one grounded citation). Enabling Graph-lite then dropped
  the `V026` seed out of the top 5 (top-5 returned article IDs
  `19, 414, 19, 4, 6`; expected article 10 was not ranked), even though that
  run still returned a grounded citation.

### Outside-corpus control

The control question asks about an annual property-tax amount that is not in
the five-law corpus. All four configurations correctly abstained:

- Correct abstention: **4/4**
- Evidence status: `outside_corpus` in all four runs
- Citations returned: **0** in all four runs
- API failures / pipeline errors: **0**

### Live token usage and timing

| Config | LLM calls | Prompt tokens | Completion tokens | Total tokens | Pacing wait |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 11 | 27,483 | 1,456 | 28,939 | 321.846 s |
| `multi_query` | 11 | 27,258 | 2,026 | 29,284 | 353.542 s |
| `concept_registry` | 11 | 26,125 | 1,474 | 27,599 | 366.446 s |
| `concept_registry_graph` | 11 | 26,125 | 1,435 | 27,560 | 366.206 s |
| **Total** | **44** | **106,991** | **6,391** | **113,382** | **1,408.04 s** |

Wall-clock elapsed time for the live evaluation run: **1,701.86 s** (about
28.4 minutes). Token totals are reported by the provider and aggregated by
the evaluator. Pacing waits are applied by the evaluator only; they are not a
runtime feature of the HTTP API.

## Reproduce

Offline evaluations need only Qdrant with the indexed collection (local
FastEmbed models are downloaded on first use) and make no Groq calls:

```powershell
python -X utf8 tools/evaluate_concept_registry.py
python -X utf8 tools/evaluate_concept_graph.py
```

The live evaluation needs `GROQ_API_KEY` and makes real, rate-limited calls
(default query IDs `N031,V026,N025`, plus `LIVE_CONTROL_OUTSIDE`):

```powershell
python -X utf8 tools/evaluate_live_rag.py
```

Useful live-evaluation flags are `--query-ids`, `--control-question`,
`--json-out`, `--itpm-limit`, and `--pacing-window-seconds`. Expect a long
run on a 7,000 ITPM tier because the evaluator deliberately waits between
calls instead of hitting provider rate limits.

## Limitations

- **Small datasets:** 30 vocabulary queries, 31 natural queries, and one
  3-query live subset cannot establish broad generalization or statistical
  significance.
- **Retrieval vs. answer quality:** offline metrics measure seed retrieval
  ranking only. Citation grounding verifies that returned citations are
  tied to retrieved evidence; it is not a human legal-correctness audit.
- **Fail-closed coverage:** the verbatim-quote check rejects some otherwise
  relevant generated answers (6/12 live in-corpus runs returned no citations),
  trading answer coverage for grounding conservatism.
- **Neutral experimental graph:** Graph-lite showed no offline retrieval gain
  on these sets and caused a `V026` seed-ranking miss in the live comparison,
  so it remains off by default.
- **Single-run live snapshot:** each live query/configuration was run once on
  one day with one Groq model and one Qdrant collection; model or index changes
  require a fresh evaluation.
- **Evaluator-only pacing:** the live evaluator paces Groq calls for the
  7,000 ITPM tier, while the API runtime has no built-in token pacer or queue.
- **Not legal advice:** evaluation scores do not replace verification against
  official Arabic legal texts.
