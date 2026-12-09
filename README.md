# HybridRAG-Eval

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-43%20passed%20%7C%2087%25%20cov-22c55e)](#automated-regression-ci)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230)](#automated-regression-ci)
[![Mypy](https://img.shields.io/badge/types-mypy%20clean-2563eb)](#automated-regression-ci)

Evaluated **Hybrid-Search RAG Workbench** for technical engineering runbooks and SRE postmortems—combining **Qdrant dense retrieval**, **technical-token-aware BM25 / SQLite FTS5**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder reranking**, **parent-document expansion**, **MMR deduplication**, **HyDE / multi-query expansion**, **citation entailment checks**, **OpenTelemetry tracing**, **hash-based incremental ingestion**, and a **statistical bootstrap CI regression gate**.

![HybridRAG-Eval Workbench Demo](docs/demo.gif)

---

## Results at a Glance

### 1. 9-Strategy Retrieval Ablation (`held_out` split: 64 answerable + 26 unanswerable, `k=5`)

Measured on `held_out` cases from the 157-case non-saturated [`golden_dataset.json`](data/eval/golden_dataset.json) (paired MRR lift vs `dense_only`: **`+0.1161`**, 95% CI **`+0.060..+0.178`**, CI Gate **PASSED**, [`reports/latest_ablation.md`](reports/latest_ablation.md)):

| Strategy | Recall@5 (95% CI) | MRR@5 (95% CI) | NDCG@5 | Ctx Prec | Ctx Rec | Cite Entail | p95 (ms) | What It Tests |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `dense_only` | 0.906 (0.84–0.96) | 0.866 (0.79–0.93) | 0.845 | 0.745 | 0.796 | 1.000 | 0.8 | Dense vector baseline |
| `sparse_only` | 0.977 (0.95–1.00) | 0.992 (0.98–1.00) | 0.962 | 0.879 | 0.956 | 1.000 | 0.9 | Technical BM25 (`40P01`, `137`, `ndots:5`) |
| `hybrid_rrf` | 0.961 (0.93–0.99) | 0.970 (0.93–1.00) | 0.937 | 0.863 | 0.920 | 1.000 | 1.6 | Weighted RRF fusion |
| `hybrid_rrf_rerank` | 0.969 (0.94–0.99) | 0.982 (0.95–1.00) | 0.954 | 0.918 | 0.927 | 1.000 | 2.5 | SRE acronym expansion + RRF + rerank |
| `hybrid_parent_doc` | 0.969 (0.94–0.99) | 0.982 (0.95–1.00) | 0.959 | **0.931** | **0.971** | 1.000 | 2.7 | Small-to-big sibling section expansion |
| `hybrid_metadata_routed` | 0.922 (0.87–0.97) | 0.977 (0.94–1.00) | 0.923 | 0.910 | 0.926 | 1.000 | 2.4 | Query-time `service_scope` routing |
| `hybrid_mmr_rerank` | **0.977** (0.95–1.00) | 0.992 (0.98–1.00) | 0.968 | 0.904 | 0.959 | 1.000 | 5.8 | Near-dup filter + MMR before rerank |
| `hybrid_hyde_rerank` | **0.977** (0.95–1.00) | **1.000** (1.00–1.00) | **0.977** | 0.919 | 0.950 | 1.000 | 2.5 | Hypothetical passage expansion (HyDE) |
| `hybrid_multiquery_rerank` | 0.969 (0.94–0.99) | 0.992 (0.98–1.00) | 0.964 | 0.899 | 0.932 | 1.000 | 3.3 | Multi-query reformulation RRF |

### 2. Embedder Comparison (`held_out`, `hybrid_rrf_rerank`)

| Embedder Backend | Model (`dim`) | Recall@5 | MRR@5 | NDCG@5 | Context Recall | p50 (ms) | p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `huggingface` | `BAAI/bge-small-en-v1.5` (384d) | **0.977** | **1.000** | **0.975** | **0.975** | 17.8 | 38.0 |
| `huggingface` | `sentence-transformers/all-MiniLM-L6-v2` (384d) | **0.977** | **1.000** | 0.972 | 0.971 | 11.0 | **20.5** |
| `tfidf` | `hash-512d` (512d) | 0.969 | 0.982 | 0.954 | 0.927 | 1.9 | 2.9 |

### 3. Realistic-Scale Benchmark (5,004 Neural Chunks & 5k → 50k Sweep, Win32 CPU)

Measured via `hybrid-rag scale-bench` ([`reports/neural_5k/scale_benchmark.md`](reports/neural_5k/scale_benchmark.md) & [`reports/scale_benchmark.md`](reports/scale_benchmark.md)):

| Scale Tier | Stack | Ingest (s) | Throughput | RSS Delta (MB) | Strategy | p50 (ms) | p95 (ms) | Recall@5 | MRR@5 |
| ---: | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **5,004** | `bge-small` + `CrossEncoder` + `qdrant` | 131.94 | 37.9 ch/s | +934.8 | `dense_only` | 26.68 | 28.96 | 1.000 | 1.000 |
| **5,004** | `bge-small` + `CrossEncoder` + `qdrant` | 131.94 | 37.9 ch/s | +934.8 | `sparse_only` | 14.25 | 20.94 | 0.975 | 0.975 |
| **5,004** | `bge-small` + `CrossEncoder` + `qdrant` | 131.94 | 37.9 ch/s | +934.8 | `hybrid_rrf` | 40.88 | 48.35 | 0.975 | 1.000 |
| **5,004** | `bge-small` + `CrossEncoder` + `qdrant` | 131.94 | 37.9 ch/s | +934.8 | `hybrid_rrf_rerank` | 394.59 | **431.93** | 0.975 | 1.000 |
| **20,004** | `tfidf` + `lexical` + `memory` | 3.46 | 5,785 ch/s | +232.6 | `dense_only` / `hybrid` | 1.71 / 77.01 | 2.05 / 100.47 | 0.820 / **0.980** | 0.780 / **0.960** |
| **50,004** | `tfidf` + `lexical` + `memory` | 6.97 | 7,178 ch/s | +646.3 | `dense_only` / `hybrid` | 3.02 / 215.60 | 3.59 / 256.95 | 0.780 / **0.980** | 0.768 / **0.940** |

### 4. Judge Calibration (50 Human-Labeled Cases, [`reports/judge_calibration.md`](reports/judge_calibration.md))

| Scorer Mode | Agreement | F1 | Cohen's κ | `wrong_number` Accuracy |
| :--- | ---: | ---: | ---: | ---: |
| Pure lexical heuristic baseline (`compute_faithfulness`) | 0.860 | 0.873 | 0.718 | 0.500 |
| Entailment-backed fallback (`LexicalEntailmentScorer`) | **0.920** | **0.920** | **0.840** | **1.000** |

*(In CI with `GEMINI_API_KEY` configured, [`.github/workflows/rag-eval-neural.yml`](.github/workflows/rag-eval-neural.yml) runs `LLMJudge` with `LLM_PROVIDER=gemini` and `ENTAILMENT_BACKEND=nli`.)*

---

## Architecture

```mermaid
flowchart LR
    U[User Query + History] --> C[Follow-up Condenser]
    C --> SC[(SQLite / Qdrant Semantic Cache)]
    SC -->|Hit >= 0.92| OUT[QueryResponse + OTel Spans]
    SC -->|Miss| R[Query Router / SRE Expansion / HyDE / Multi-Query]

    DOCS[Runbooks MD/PDF/HTML/JSON] --> SAN[Prompt Injection Scrubber]
    SAN --> HASH[SHA-256 Incremental Hasher]
    HASH --> CH[Section/Code/Table Chunker]
    CH --> QD[(Qdrant Dense Index)]
    CH --> BM[(BM25 / SQLite FTS5)]

    R --> QD
    R --> BM
    QD --> RRF[Weighted RRF Fusion]
    BM --> RRF
    RRF --> MMR[MMR + Near-Dup Filter]
    MMR --> CE[Cross-Encoder Reranker]
    CE --> PD[Parent-Section Expander]
    PD --> REF{Score >= Threshold?}
    REF -->|No| OUT
    REF -->|Yes| LLM[Gemini / OpenAI / Ollama / Mock]
    LLM --> ENT[Citation Entailment Check]
    ENT --> OUT
    OUT --> SC
    OUT --> FB[Thumbs Up/Down -> Golden Candidates]
    ING[Re-ingest / Delete doc_id] -.->|Selective Invalidate| SC
```

---

## What I Learned (Surprising Empirical Findings)

1. **Sparse (`BM25`) beat Dense at 50k chunks—while `rank-bm25` became the latency bottleneck.**
   At 50,004 chunks, dense hash embeddings fell from `0.900` (5k) to `0.780` Recall@5 as distractor density increased, whereas technical-token-aware BM25 held **`0.980` Recall@5**. However, `rank-bm25`'s pure-Python full-corpus scan grew linearly from `20.9 ms` p95 at 5k to **`242.35 ms` p95 at 50k**—even after switching final top-k selection to `np.argpartition`. Switching sparse scoring to an inverted index (`SQLiteFTS5Retriever` or Qdrant native sparse vectors) is essential past ~20k chunks.

2. **Cross-Encoder reranking dominated CPU tail latency (`88%` of `431.9 ms` p95 at 5,004 chunks).**
   Tiny-corpus benchmarks with hash embeddings (`4.7 ms` p95) completely hid this cost: with real `BAAI/bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2`, `hybrid_rrf` already hit **`48.35 ms` p95** (`MRR@5 1.000`), while reranking 20 candidates added `~380 ms` on CPU. Likewise, `all-MiniLM-L6-v2` matched `bge-small` on held-out `MRR@5` (`1.000`) at **1.85× lower p95 latency (`20.5 ms` vs `38.0 ms`)**.

3. **Query-time metadata routing *hurt* Recall@5 (`0.969 → 0.922`).**
   Even with a multi-domain guard and unfiltered backfill, hard `service_scope` inference in `hybrid_metadata_routed` shaved off `conflicting_stale` and cross-cutting runbooks whose scope strings didn't align cleanly with query nouns. By contrast, **small-to-big parent-section expansion (`hybrid_parent_doc`)** lifted Context Recall `+4.4 pts` (`0.927 → 0.971`) and **HyDE (`hybrid_hyde_rerank`)** hit **`1.000` MRR@5** without throwing away recall.

4. **Lexical faithfulness metrics pass wrong-number hallucinations; entailment verification catches them.**
   On our 50-case human-labeled calibration slice `wrong_number` (e.g., citing `Exit Code 139` when the retrieved chunk states `Exit Code 137`), sentence-level token overlap scored only **`0.500` accuracy**. Adding numeric/code entailment verification jumped `wrong_number` detection to **`1.000`** and overall Cohen's κ from `0.718 → 0.840`.

5. **An async load test caught a real SQLite thread-safety crash.**
   Firing 40 concurrent async `/api/query` requests raised `sqlite3.InterfaceError` inside `SemanticCache._prune_expired()` across `asyncio.to_thread` workers despite `check_same_thread=False`. Adding per-store `threading.Lock()` synchronization eliminated all concurrent errors cleanly.

---

## Quickstart & CLI

### 1. Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Start API + Interactive Evaluation Console
```bash
python -m hybrid_rag.cli serve --port 8000
```
Open `http://127.0.0.1:8000` to:
- Query across all **9 retrieval strategies** with async SSE streaming (`POST /api/query/stream`), multi-turn session memory, metadata filtering, and click-to-focus citations showing **unentailed citation warnings**.
- Inspect stage latency waterfalls, per-request token/USD cost, and OpenTelemetry `trace_id`/spans (`/api/traces`).
- Rate answers with **Thumbs Up / Thumbs Down** (`POST /api/feedback`) to capture failures as candidate golden cases and promote them (`POST /api/feedback/{id}/promote`).
- Run the ablation workbench, hyperparameter sweep, live ingestion with prompt-injection scanning (`POST /api/ingest`), and Prometheus metrics (`/metrics`).

### 3. CLI Workflows
```bash
# Run 9-strategy ablation + bootstrap CI gate + 3-way embedder comparison
python -m hybrid_rag.cli eval --ci --ci-fast --split held_out --compare-embedders "huggingface:BAAI/bge-small-en-v1.5,huggingface:sentence-transformers/all-MiniLM-L6-v2,tfidf:hash-512d"

# Calibrate LLMJudge against 50 human-labeled cases
python -m hybrid_rag.cli calibrate-judge --fast

# Download public K8s / SRE / postmortem runbooks & materialize 5k-50k corpus
python -m hybrid_rag.cli fetch-corpus --target-chunks 5000

# Benchmark ingest throughput, RSS memory, and p50/p95/p99 across 5k-50k chunks
python -m hybrid_rag.cli scale-bench --tiers 5000,20000,50000 --fast --save-dir reports
python -m hybrid_rag.cli scale-bench --tiers 5000 --embedding-backend huggingface --reranker-backend cross-encoder --vector-store qdrant --save-dir reports/neural_5k

# Sweep chunk size, RRF k, and weights (tune -> held_out validation)
python -m hybrid_rag.cli tune --fast
```

### 4. Docker Deployment (API + Standalone Qdrant)
```bash
docker compose up --build
```
Copy `.env.example` to `.env` to configure `GEMINI_API_KEY`, `OPENAI_API_KEY`, `OLLAMA_BASE_URL`, `API_KEY`, `CACHE_BACKEND=qdrant`, `QDRANT_SPARSE_ENABLED=true`, or `ENTAILMENT_BACKEND=nli`.

---

## Automated Regression CI

[`.github/workflows/rag-eval-ci.yml`](.github/workflows/rag-eval-ci.yml) runs on every push/PR, and [`.github/workflows/rag-eval-neural.yml`](.github/workflows/rag-eval-neural.yml) runs weekly/manually with HuggingFace + CrossEncoder + NLI entailment + `LLMJudge`:
1. `ruff check src tests` & `mypy src` (33 source files).
2. `pytest -v --cov=hybrid_rag --cov-fail-under=80` (43 tests, ~87.5% coverage including concurrent load tests, cache invalidation, injection sanitization, scale benchmarks, calibration, and all 9 retrieval strategies).
3. `python -m hybrid_rag.cli eval --ci --ci-fast --split held_out` gating on `eval_thresholds_fast.yaml` / `eval_thresholds.yaml` using percentile bootstrap confidence intervals and publishing reports to `$GITHUB_STEP_SUMMARY`.
