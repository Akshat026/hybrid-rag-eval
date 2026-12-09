# HybridRAG-Eval Scale Benchmark (5k–50k+ Chunks)

- **Timestamp (UTC):** 2026-12-09T12:48:38Z
- **Platform:** `win32` | **top_k:** `5` | **Corpus:** `C:\Users\aksha\Downloads\New folder (4)\data\corpus`

## Ingestion Throughput & Memory Scaling

| Target Chunks | Actual Chunks | Docs | Embedder (`dim`) | Reranker | Vector Store | Ingest (s) | Throughput (chunks/s) | RSS Delta (MB) | Est. Vectors (MB) |
| ---: | ---: | ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 5,000 | 5,004 | 994 | `huggingface` (384d) | `cross-encoder` | `qdrant` | 131.94 | 37.9 | 934.8 | 7.3 |

## Query Latency (`p50`/`p95`/`p99`) & Quality Under Scale

| Chunks | Embedder + Reranker | Strategy | Queries | p50 (ms) | p95 (ms) | p99 (ms) | QPS | Recall@k | MRR@k |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,004 | `huggingface` + `cross-encoder` | `dense_only` | 20 | 26.68 | 28.96 | 29.14 | 37.4 | 1.000 | 1.000 |
| 5,004 | `huggingface` + `cross-encoder` | `sparse_only` | 20 | 14.25 | 20.94 | 22.70 | 67.4 | 0.975 | 0.975 |
| 5,004 | `huggingface` + `cross-encoder` | `hybrid_rrf` | 20 | 40.88 | 48.35 | 50.46 | 24.1 | 0.975 | 1.000 |
| 5,004 | `huggingface` + `cross-encoder` | `hybrid_rrf_rerank` | 20 | 394.59 | 431.93 | 434.23 | 2.5 | 0.975 | 1.000 |
