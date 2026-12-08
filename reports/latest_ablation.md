# Hybrid-Search RAG Ablation Report

- **Timestamp (UTC):** 2026-12-08T15:38:26Z
- **Embedding Backend:** `huggingface` | **Reranker:** `cross-encoder` | **LLM:** `mock` | **k:** `5`

| Strategy | Recall@k | MRR@k | NDCG@k | Context Prec | Context Rec | Faithfulness | Answer Rel | p50 (ms) | p95 (ms) | Avg Cost ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` | 1.000 | 1.000 | 0.997 | 0.891 | 0.938 | 1.000 | 0.706 | 129.4 | 232.8 | $0.00000 |
| `sparse_only` | 0.979 | 1.000 | 0.984 | 0.923 | 0.967 | 1.000 | 0.700 | 1.7 | 2.3 | $0.00000 |
| `hybrid_rrf` | 1.000 | 1.000 | 0.994 | 0.906 | 0.961 | 1.000 | 0.709 | 52.7 | 123.9 | $0.00000 |
| `hybrid_rrf_rerank` | 0.979 | 1.000 | 0.984 | 0.924 | 0.992 | 1.000 | 0.700 | 611.4 | 891.7 | $0.00000 |

## Ablation Lift (`hybrid_rrf_rerank` vs `dense_only`)
- **Recall@5 delta:** `-0.021`
- **MRR@5 delta:** `+0.000`
- **Context Recall delta:** `+0.054`

## CI Regression Gate: **PASSED** (`hybrid_rrf_rerank`)
- All quality, latency, and cost thresholds passed.
