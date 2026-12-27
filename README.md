# Moroccan Legal RAG

A cross-lingual retrieval-augmented generation (RAG) showcase for Moroccan
legal texts. It answers questions in Arabic, Moroccan Darija, French, and
English over a small corpus of official laws, returns citations and an
official Arabic excerpt, and abstains when the retrieved evidence is
insufficient or outside the corpus.

The project combines local hybrid retrieval (FastEmbed dense + sparse vectors
in Qdrant, reciprocal rank fusion, and a FlashRank Arabic reranker) with a
LangGraph answer workflow backed by Groq. It includes a FastAPI service and a
small static web UI.

> This is a portfolio/showcase prototype, not a production legal-advice
> system or an official source of Moroccan law. Always verify answers against
> the official Arabic texts.

## Corpus

The catalog in [`src/catalog.py`](src/catalog.py) covers five official texts:

- Code du Travail (Law 65-99)
- Code de Commerce (Law 15-95)
- Law 09-08 on the protection of personal data
- Banking Law 103-12 on credit institutions and similar bodies
- Law 55-19 on the simplification of administrative procedures and formalities

The PDFs, generated chunks, and local Qdrant data are runtime assets and are
not intended to be committed.

## Architecture

```text
Source PDFs
  -> Qalam extraction / profiling / legal tree / recursive chunking
  -> FastEmbed dense + sparse embeddings
  -> Qdrant collection (moroccan_law_qalam_e5_small_v1)

Question
  -> LangGraph: analyze_query
       language detection + Groq query analysis
       optional terminology / concept-registry expansion
       optional multi-query reformulation
    -> retrieve
       dense + sparse prefetch in Qdrant (RRF fusion)
       FlashRank reranking -> top 5 seeds
       provision-context expansion within the 5-chunk budget
    -> grade_documents
       evidence sufficiency / out-of-corpus grading
    -> generate_answer
       grounded generation + citation and verbatim-quote checks
       fail-closed fallback/abstention when evidence is insufficient
  -> FastAPI response: answer, official_arabic_excerpt, citations,
     confidence_score, language, latency_ms
```

Key behavior:

- **Grounded citations:** answers must be supported by retrieved chunks and
  citations returned by `POST /v1/ask`.
- **Abstention:** the grader can classify a request as insufficient,
  out-of-corpus, or otherwise not answerable from the indexed texts.
- **Context budget:** `RAG_CONTEXT_MAX_CHUNKS=5` keeps the reranked seed
  chunks and stays within the on-demand Groq input-tokens-per-minute tier.
- **Experimental flags off by default:** multi-query, terminology mapping,
  concept registry, and Graph-lite concept traversal are disabled unless
  explicitly enabled. Graph-lite is default-off based on the evaluation in
  [`EVALUATION.md`](EVALUATION.md).

## Repository layout

```text
src/
  api/             FastAPI app, schemas, auth, readiness, static UI
  ingestion/       Qalam extraction, profiling, tree building, chunking
  rag/             Graph workflow, retriever, prompts, LLM client, concepts
  catalog.py       Official law catalog
  config.py        Typed settings loaded from .env
  embeddings.py    FastEmbed dense/sparse embeddings
  vectorstore.py   Qdrant client helpers
tests/             Unit and integration tests (mocked external services)
tools/             Ingestion, indexing, retrieval, evaluation, and deploy scripts
evaluation/        Evaluation datasets and JSON reports
Dockerfile         Container image for Azure Container Apps deployment
```

## Quick start

### Prerequisites

- Python 3.11+
- Qdrant (local binary or Qdrant Cloud)
- A Groq API key for live query analysis, grading, and answer generation
- Optional: Azure Blob Storage and Azure AI Document Intelligence credentials
  for the legacy ingestion path; the local Qalam pipeline does not call Azure

### Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`. The first run
downloads the FastEmbed model and FlashRank reranker into the local cache.

### Configure

```powershell
Copy-Item .env.example .env
```

Edit `.env` and at minimum set `GROQ_API_KEY` and your Qdrant settings. The
Azure entries can keep their placeholder values if you are not running the
legacy Azure ingestion path. Never commit `.env`; `.env.example` documents all
settings and defaults.

### Run Qdrant locally (Windows)

The repository expects a local Qdrant REST endpoint at `http://localhost:6333`.
With Qdrant installed separately, start it directly. On Windows, the project
includes helper scripts for a local Qdrant binary:

```powershell
$url = "https://github.com/qdrant/qdrant/releases/download/v1.20.3/qdrant-x86_64-pc-windows-msvc.zip"
Invoke-WebRequest -Uri $url -OutFile tools\qdrant\qdrant.zip -UseBasicParsing
Expand-Archive -Path tools\qdrant\qdrant.zip -DestinationPath tools\qdrant -Force
powershell -ExecutionPolicy Bypass -File tools\qdrant\start-qdrant.ps1
```

The helper starts `tools\qdrant\qdrant.exe` with storage in
`data\qdrant_storage`. Check `http://localhost:6333/dashboard` and stop it with
`Stop-Process -Name qdrant`. Set `QDRANT_URL` and `QDRANT_API_KEY` in `.env` to
use another Qdrant instance.

### Build the local index (optional if already indexed)

Place the five source PDFs in `data/raw/` (the raw PDF filenames must resolve
to catalog laws), then run:

```powershell
python -X utf8 tools/run_qalam_pipeline.py
python -X utf8 tools/index_qalam.py --recreate
```

The first command extracts, profiles, builds the legal tree, and writes final
chunks under `data/qalam_final_chunks`. It uses cached document profiles when
available, can call Groq to profile new documents, and accepts `--no-llm` to
require cached profiles only. The second command embeds the chunks and
rebuilds the configured Qdrant collection.

### Run the API

```powershell
python -X utf8 -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Useful endpoints:

| Endpoint | Purpose |
| --- | --- |
| `GET /health/live` | Process liveness |
| `GET /health/ready` | Configuration, Qdrant, and collection readiness |
| `POST /v1/ask` | Ask a question |
| `GET /` | Static web UI |
| `GET /docs` | Interactive OpenAPI documentation |

Ask a question:

```bash
curl -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Quels principes généraux encadrent la relation entre l’administration et l’usager ?","user_perspective":"administrative_user"}'
```

`question` must be 3–1000 characters after whitespace normalization;
`user_perspective` is optional. The response has keys `answer`,
`official_arabic_excerpt`, `citations`, `confidence_score`, `language`, and
`latency_ms`. If `API_ACCESS_KEY` is set, send
`Authorization: Bearer <API_ACCESS_KEY>` on API requests.

## Deploy to Azure (optional demo)

The repository includes a `Dockerfile` and a minimal demo deployer,
`tools/deploy_azure.ps1`. The running container needs an external Qdrant
collection and a Groq API key; Azure Blob Storage and Document Intelligence
are only used by the legacy ingestion path.

1. Index the local chunks into Qdrant Cloud (one-time; requires
   `data/qalam_final_chunks/` from the pipeline above):

```powershell
$env:QDRANT_URL = "https://<cluster>..."
$env:QDRANT_API_KEY = "<qdrant-api-key>"
python -X utf8 tools/index_qalam.py --recreate
```

2. Build and test the container locally (optional; with Qdrant running on the
   host):

```powershell
docker build -t moroccan-law-rag:v1 .
docker run --rm -p 8000:8000 --env-file .env `
  -e QDRANT_URL=http://host.docker.internal:6333 moroccan-law-rag:v1
```

3. Deploy to Azure Container Apps (Azure CLI required):

```powershell
az login
.\tools\deploy_azure.ps1 `
  -ResourceGroup rg-rag-demo `
  -AcrName <uniqueacrname> `
  -QdrantUrl "https://<cluster>..." `
  -QdrantApiKey "<qdrant-api-key>" `
  -GroqApiKey "<groq-api-key>"
```

The script creates the resource group, Azure Container Registry, Container
Apps environment, and app; builds and pushes the image; sets secrets; and
prints the public URL. It provisions the required placeholder `AZURE_*`
settings and uses 1 vCPU / 2 GiB with 0–1 replicas (cold starts download the
local ONNX models). Check `/health/ready` after deployment. Leave
`API_ACCESS_KEY` unset for the built-in web UI demo because the UI does not
send bearer tokens. Remove everything with
`az group delete --name rg-rag-demo --yes`.

## Configuration highlights

All settings are in [`.env.example`](.env.example) and parsed by
[`src/config.py`](src/config.py). The main knobs are:

| Area | Settings | Default / notes |
| --- | --- | --- |
| Qdrant | `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION` | Collection `moroccan_law_qalam_e5_small_v1` |
| Embeddings | `HF_EMBEDDING_MODEL`, `HF_EMBEDDING_DIM`, `HF_EMBEDDING_BATCH_SIZE` | `intfloat/multilingual-e5-small`, 384 dimensions |
| Retrieval | `RETRIEVAL_PREFETCH_LIMIT`, `RETRIEVAL_TOP_K`, `RERANK_TOP_K`, `FLASHRANK_MODEL` | 24 / 10 / 5 / `miniReranker_arabic_v1` |
| Context | `RAG_CONTEXT_MAX_CHUNKS`, `RAG_CONTEXT_FETCH_LIMIT` | 5 / 64 |
| Groq | `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_TIMEOUT_SECONDS`, `GROQ_MAX_RETRIES` | `GROQ_MODEL=qwen/qwen3.8-27b` |
| Feature flags | `RAG_ENABLE_MULTI_QUERY`, `RAG_ENABLE_TERMINOLOGY_MAPPING`, `RAG_ENABLE_CONCEPT_REGISTRY`, `RAG_ENABLE_CONCEPT_GRAPH` | All `false` by default |
| Answer cache | `RAG_ANSWER_CACHE_TTL_SECONDS`, `RAG_ANSWER_CACHE_MAX_ENTRIES` | 600 seconds / 128 entries, in-process |
| API hardening | `API_ACCESS_KEY`, `API_CORS_ORIGINS`, `API_REQUEST_TIMEOUT_SECONDS`, `API_READINESS_TIMEOUT_SECONDS` | Empty key disables bearer auth; CORS is an explicit allowlist |
| Tracing | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | Optional Langfuse tracing |

The API runtime does not add client-side Groq token pacing. The live
evaluation script does, using a sliding window (`--itpm-limit`, default 7000,
and `--pacing-window-seconds`, default 61), to stay within an on-demand Groq
tier. The API maps Groq rate limits to HTTP 429.

## Evaluation and tests

The evaluation summary, methodology, live Groq results, and limitations are in
[`EVALUATION.md`](EVALUATION.md). Machine-readable reports are:

- [`evaluation/live_rag_evaluation.json`](evaluation/live_rag_evaluation.json)
- [`evaluation/concept_registry_evaluation.json`](evaluation/concept_registry_evaluation.json)
- [`evaluation/concept_graph_evaluation.json`](evaluation/concept_graph_evaluation.json)

The offline retrieval evaluations make zero LLM calls and expect Qdrant to be
running. The live evaluation makes real Groq calls and is paced to the
configured ITPM limit:

```powershell
python -X utf8 tools/evaluate_concept_registry.py
python -X utf8 tools/evaluate_concept_graph.py
python -X utf8 tools/evaluate_live_rag.py
```

Run the automated test suite:

```powershell
python -X utf8 -m pytest -q
```

## Known limitations

- **Small showcase scope:** five laws and small evaluation datasets; results
  are directional, not a benchmark for production legal QA.
- **Fail-closed generation:** the live evaluation recorded 6 of 12 in-corpus
  runs as `incomplete` with no citations because generated quotes did not pass
  the verbatim-grounding check. This is intentional fail-closed behavior, but
  it limits response coverage.
- **Graph-lite stays experimental:** offline graph traversal was neutral on
  the evaluation sets, so `RAG_ENABLE_CONCEPT_GRAPH` remains `false`.
- **Experimental feature flags:** multi-query, terminology mapping, and the
  concept registry are implemented and tested but default-off.
- **Single-process runtime assumptions:** the answer cache and Qdrant local
  setup are not a distributed production deployment; there is no upload,
  user-management, or horizontal-scaling layer.
- **Rate limits:** generation depends on Groq availability and quotas; the API
  itself does not pace or queue requests.
- **No legal advice:** answers are informational and should be checked against
  official Arabic legal sources.
