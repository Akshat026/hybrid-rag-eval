# HybridRAG-Eval Scale Benchmark (5k–50k+ Chunks)

- **Timestamp (UTC):** 2026-12-09T12:49:25Z
- **Platform:** `win32` | **top_k:** `5` | **Corpus:** `C:\Users\aksha\Downloads\New folder (4)\data\corpus`

## Ingestion Throughput & Memory Scaling

| Target Chunks | Actual Chunks | Docs | Embedder (`dim`) | Reranker | Vector Store | Ingest (s) | Throughput (chunks/s) | RSS Delta (MB) | Est. Vectors (MB) |
| ---: | ---: | ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 5,000 | 5,004 | 994 | `tfidf` (512d) | `lexical` | `memory` | 0.90 | 5,589.2 | 70.1 | 9.8 |
| 20,000 | 20,004 | 3,994 | `tfidf` (512d) | `lexical` | `memory` | 3.46 | 5,785.3 | 232.6 | 39.1 |
| 50,000 | 50,004 | 9,994 | `tfidf` (512d) | `lexical` | `memory` | 6.97 | 7,178.5 | 646.3 | 97.7 |

## Query Latency (`p50`/`p95`/`p99`) & Quality Under Scale

| Chunks | Embedder + Reranker | Strategy | Queries | p50 (ms) | p95 (ms) | p99 (ms) | QPS | Recall@k | MRR@k |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,004 | `tfidf` + `lexical` | `dense_only` | 25 | 0.72 | 0.93 | 1.19 | 1337.5 | 0.900 | 0.821 |
| 5,004 | `tfidf` + `lexical` | `sparse_only` | 25 | 15.21 | 24.19 | 26.74 | 59.6 | 0.980 | 0.980 |
| 5,004 | `tfidf` + `lexical` | `hybrid_rrf` | 25 | 15.60 | 21.97 | 24.54 | 62.0 | 1.000 | 0.913 |
| 5,004 | `tfidf` + `lexical` | `hybrid_rrf_rerank` | 25 | 15.65 | 20.67 | 21.70 | 61.4 | 1.000 | 0.960 |
| 20,004 | `tfidf` + `lexical` | `dense_only` | 25 | 1.71 | 2.05 | 2.06 | 566.4 | 0.820 | 0.780 |
| 20,004 | `tfidf` + `lexical` | `sparse_only` | 25 | 73.44 | 111.08 | 129.57 | 13.2 | 0.980 | 0.980 |
| 20,004 | `tfidf` + `lexical` | `hybrid_rrf` | 25 | 72.48 | 103.84 | 110.89 | 13.7 | 0.980 | 0.890 |
| 20,004 | `tfidf` + `lexical` | `hybrid_rrf_rerank` | 25 | 77.01 | 100.47 | 108.70 | 12.9 | 0.980 | 0.960 |
| 50,004 | `tfidf` + `lexical` | `dense_only` | 25 | 3.02 | 3.59 | 4.00 | 318.6 | 0.780 | 0.768 |
| 50,004 | `tfidf` + `lexical` | `sparse_only` | 25 | 160.34 | 242.35 | 257.71 | 5.9 | 0.980 | 0.980 |
| 50,004 | `tfidf` + `lexical` | `hybrid_rrf` | 25 | 173.69 | 220.84 | 268.33 | 5.8 | 0.980 | 0.863 |
| 50,004 | `tfidf` + `lexical` | `hybrid_rrf_rerank` | 25 | 215.60 | 256.95 | 338.81 | 4.6 | 0.980 | 0.940 |
