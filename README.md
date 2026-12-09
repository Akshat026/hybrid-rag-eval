# HybridRAG-Eval

Production-grade **Hybrid-Search RAG** system for technical engineering runbooks and documentation—combining **Qdrant dense vector search**, **technical-token-aware BM25**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder reranking**, **SQLite semantic query caching**, an **interactive FastAPI evaluation dashboard**, and an **automated GitHub Actions regression gate**.

---

## Architecture

```
                         ┌───────────────────────────┐
   User Query ──────────►│  Embed Query (BGE-small)  │
                         └─────────────┬─────────────┘
                                       │
                                       ▼
                         ┌───────────────────────────┐   Hit (cos ≥ 0.92)
                         │  SQLite Semantic Cache    ├────────────────────► Cached Response (<5 ms, $0)
                         └─────────────┬─────────────┘
                                       │ Miss
                      ┌────────────────┴────────────────┐
                      ▼                                 ▼
         ┌─────────────────────────┐       ┌─────────────────────────┐
         │  Qdrant Dense Search    │       │  BM25Okapi Sparse Index │
         │  (BAAI/bge-small-en)    │       │  (preserves 40P01, 137, │
         └────────────┬────────────┘       │   ndots:5, HTTP 502)    │
                      │                    └────────────┬────────────┘
                      └────────────────┬────────────────┘
                                       ▼
                         ┌───────────────────────────┐
                         │ Reciprocal Rank Fusion    │
                         │ RRF(d) = Σ w / (k + rank) │
                         └─────────────┬─────────────┘
                                       ▼
                         ┌───────────────────────────┐
                         │ Cross-Encoder Reranker    │
                         │ (ms-marco-MiniLM-L-6-v2)  │
                         └─────────────┬─────────────┘
                                       ▼
                         ┌───────────────────────────┐
                         │ Pluggable Grounded LLM    │
                         │ (Mock | Gemini | OpenAI | │
                         │  Ollama) + [chunk] cites  │
                         └───────────────────────────┘
```

---

## 4-Way Ablation Benchmark (24 Golden Runbook Queries, `k=5`)

Measured locally with `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, Qdrant, and grounded synthesis (`reports/baseline_ablation.json`):

| Strategy | Recall@5 | MRR@5 | NDCG@5 | Context Precision | Context Recall | Faithfulness | Answer Relevance | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` | 1.000 | 1.000 | 0.997 | 0.891 | 0.938 | 1.000 | 0.706 | 51.5 | 114.0 |
| `sparse_only` | 0.979 | 1.000 | 0.984 | 0.923 | 0.967 | 1.000 | 0.700 | 1.6 | 2.3 |
| `hybrid_rrf` | 1.000 | 1.000 | 0.994 | 0.906 | 0.961 | 1.000 | 0.709 | 51.7 | 84.9 |
| `hybrid_rrf_rerank` | 0.979 | 1.000 | 0.984 | **0.924** | **0.992** | **1.000** | 0.700 | 1016.1 | 1755.6 |

Key takeaway: Adding BM25 + RRF + Cross-Encoder reranking lifts **Context Recall from 0.938 to 0.992 (+5.4%)** and **Context Precision from 0.891 to 0.924 (+3.3%)**, ensuring the LLM receives exact error codes (`SQLSTATE 40P01`, `Exit Code 137`, `ndots:5`) alongside conceptual context.

---

## Quickstart

### 1. Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure (Optional)
Copy `.env.example` to `.env` if you want to enable Gemini, OpenAI, or Ollama instead of the built-in zero-key `GroundedMockLLM`:
```bash
cp .env.example .env
```

### 3. Start the API & Interactive Evaluation Dashboard
```bash
python -m hybrid_rag.cli serve --port 8000
```
Open `http://127.0.0.1:8000` in your browser to:
- Query the runbooks across `hybrid_rrf_rerank`, `hybrid_rrf`, `dense_only`, and `sparse_only` with **native async SSE streaming** (`POST /api/query/stream`), **persistent multi-turn sessions**, **rich metadata filtering** (`doc_id` lists, `__contains`), and **low-confidence refusal thresholds**
- Inspect per-stage latency waterfalls, SQLite/Qdrant semantic cache hits, clickable citations with Markdown/code rendering, and per-chunk **Dense / BM25 / RRF / Rerank** scores
- Run the 4-way ablation benchmark (with optional `--llm-judge` and **Hyperparameter Sweep**), and view **Category Breakdowns**, **Baseline Diffs**, and CI regression gate status
- Upload (single or async `/api/ingest/batch`) or delete custom `.md`, `.txt`, `.html`, `.pdf`, or `.json` documents live (`DELETE /api/corpus/{doc_id}`), and scrape Prometheus telemetry at `/metrics`

### 4. CLI Commands
```bash
# Ingest/rebuild corpus index
python -m hybrid_rag.cli ingest --rebuild

# Run a single query
python -m hybrid_rag.cli query "How do I fix PostgreSQL SQLSTATE 40P01 deadlocks?"

# Run full HuggingFace + CrossEncoder ablation & CI gate
python -m hybrid_rag.cli eval --ci

# Run fast deterministic offline CI gate (no model downloads; supports --sparse-backend fts5 and --llm-judge)
python -m hybrid_rag.cli eval --ci --ci-fast

# Sweep chunk_size, rrf_k, and dense/sparse weights
python -m hybrid_rag.cli tune --fast
```

### 5. Docker Deployment (API + Standalone Qdrant)
```bash
docker compose up --build
```
This starts a standalone `qdrant/qdrant` container (`:6333`) alongside the FastAPI app (`:8000`) configured with SQLite FTS5 (`SPARSE_BACKEND=fts5`) and persistent Docker volumes. Set `API_KEY`, `RATE_LIMIT_RPM`, `MAX_UPLOAD_BYTES`, `CACHE_BACKEND=qdrant`, `QDRANT_SPARSE_ENABLED=true`, and `JSON_LOGS=true` in `.env` as needed.

---

## Automated Regression CI

`.github/workflows/rag-eval-ci.yml` runs on every push and pull request (and `.github/workflows/rag-eval-neural.yml` runs the full HuggingFace + CrossEncoder suite on a weekly schedule or manual dispatch):
1. Runs `ruff check src tests` and `mypy src` for linting and static type checking.
2. Executes `pytest -v --cov=hybrid_rag --cov-fail-under=80` covering async/sync LLM providers, token/code/table-aware chunking, BM25/FTS5/Qdrant-sparse retrieval, metadata filtering, SQLite/Qdrant semantic caching, persistent sessions/rate-limiting, SSE streaming, `/metrics`, and evaluation/tuning.
3. Runs `python -m hybrid_rag.cli eval --ci --ci-fast` against `config/eval_thresholds_fast.yaml` (or `config/eval_thresholds.yaml` for full neural runs), failing the build if retrieval or faithfulness metrics regress.
4. Publishes the Markdown ablation table (including category breakdowns and baseline diffs) to `$GITHUB_STEP_SUMMARY` and uploads `reports/` as a build artifact.
