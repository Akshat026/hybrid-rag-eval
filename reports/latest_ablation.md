# Hybrid-Search RAG Ablation Report

- **Timestamp (UTC):** 2026-12-09T11:47:13Z
- **Embedding Backend:** `tfidf` | **Reranker:** `lexical` | **LLM:** `mock` | **k:** `5`

| Strategy | Recall@k | MRR@k | NDCG@k | Context Prec | Context Rec | Faithfulness | Answer Rel | p50 (ms) | p95 (ms) | Avg Cost ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` | 0.958 | 0.931 | 0.938 | 0.806 | 0.676 | 1.000 | 0.489 | 0.7 | 1.1 | $0.00000 |
| `sparse_only` | 0.979 | 1.000 | 0.984 | 0.900 | 0.975 | 1.000 | 0.507 | 0.5 | 0.7 | $0.00000 |
| `hybrid_rrf` | 1.000 | 0.979 | 0.981 | 0.869 | 0.851 | 1.000 | 0.506 | 0.9 | 1.2 | $0.00000 |
| `hybrid_rrf_rerank` | 1.000 | 0.979 | 0.978 | 0.900 | 0.917 | 1.000 | 0.499 | 1.9 | 2.6 | $0.00000 |

## Ablation Lift (`hybrid_rrf_rerank` vs `dense_only`)
- **Recall@5 delta:** `+0.042`
- **MRR@5 delta:** `+0.049`
- **Context Recall delta:** `+0.240`

## CI Regression Gate: **PASSED** (`hybrid_rrf_rerank`)
- All quality, latency, and cost thresholds passed.
