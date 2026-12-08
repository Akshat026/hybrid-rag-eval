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
- Query the runbooks across `hybrid_rrf_rerank`, `hybrid_rrf`, `dense_only`, and `sparse_only`
- Inspect per-stage latency waterfalls, semantic cache hits, and per-chunk **Dense / BM25 / RRF / Rerank** scores
- Run the 4-way ablation benchmark and view CI regression gate status
- Upload custom `.md`, `.txt`, `.pdf`, or `.json` documents live

### 4. CLI Commands
```bash
# Ingest/rebuild corpus index
python -m hybrid_rag.cli ingest --rebuild

# Run a single query
python -m hybrid_rag.cli query "How do I fix PostgreSQL SQLSTATE 40P01 deadlocks?"

# Run full HuggingFace + CrossEncoder ablation & CI gate
python -m hybrid_rag.cli eval --ci

# Run fast deterministic offline CI gate (no model downloads)
python -m hybrid_rag.cli eval --ci --ci-fast
```

---

## Automated Regression CI

`.github/workflows/rag-eval-ci.yml` runs on every push and pull request:
1. Executes `pytest -v` covering chunking, technical BM25 tokenization, RRF fusion, semantic cache hit/invalidation, IR/faithfulness metrics, and FastAPI endpoints.
2. Runs `python -m hybrid_rag.cli eval --ci --ci-fast` against `config/eval_thresholds_fast.yaml` (or `config/eval_thresholds.yaml` for full neural runs), failing the build if retrieval or faithfulness metrics regress.
3. Publishes the Markdown ablation table directly to `$GITHUB_STEP_SUMMARY` and uploads `reports/` as a build artifact.
