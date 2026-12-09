# Hybrid-Search RAG Ablation Report

- **Timestamp (UTC):** 2026-12-09T11:54:14Z
- **Embedding Backend:** `tfidf` | **Reranker:** `lexical` | **LLM:** `mock` | **k:** `5`

| Strategy | Recall@k | MRR@k | NDCG@k | Context Prec | Context Rec | Faithfulness | Answer Rel | p50 (ms) | p95 (ms) | Avg Cost ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` | 0.958 | 0.931 | 0.938 | 0.806 | 0.676 | 1.000 | 0.489 | 1.1 | 1.9 | $0.00000 |
| `sparse_only` | 0.979 | 1.000 | 0.984 | 0.900 | 0.975 | 1.000 | 0.507 | 0.9 | 1.3 | $0.00000 |
| `hybrid_rrf` | 1.000 | 0.979 | 0.981 | 0.869 | 0.851 | 1.000 | 0.506 | 1.7 | 2.3 | $0.00000 |
| `hybrid_rrf_rerank` | 1.000 | 0.979 | 0.978 | 0.900 | 0.917 | 1.000 | 0.499 | 2.9 | 4.3 | $0.00000 |

## Ablation Lift (`hybrid_rrf_rerank` vs `dense_only`)
- **Recall@5 delta:** `+0.042`
- **MRR@5 delta:** `+0.049`
- **Context Recall delta:** `+0.240`

## Category Breakdown (`hybrid_rrf_rerank`)
| Category | Cases | Recall@k | MRR@k | NDCG@k | Context Rec | Faithfulness | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `conceptual` | 9 | 1.000 | 1.000 | 1.000 | 0.844 | 1.000 | 4.0 |
| `exact_error_code` | 8 | 1.000 | 1.000 | 1.000 | 0.975 | 1.000 | 4.7 |
| `procedural` | 7 | 1.000 | 0.929 | 0.926 | 0.943 | 1.000 | 3.8 |

## Baseline Diff (vs `reports/baseline_ablation.json`)
| Strategy | Recall Δ | MRR Δ | NDCG Δ | Ctx Prec Δ | Ctx Rec Δ | Faith Δ | p95 Δ (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` | -0.042 | -0.069 | -0.059 | -0.086 | -0.261 | +0.000 | -231.0 |
| `sparse_only` | +0.000 | +0.000 | +0.000 | -0.023 | +0.008 | +0.000 | -1.0 |
| `hybrid_rrf` | +0.000 | -0.021 | -0.013 | -0.037 | -0.110 | +0.000 | -121.6 |
| `hybrid_rrf_rerank` | +0.021 | -0.021 | -0.005 | -0.024 | -0.075 | +0.000 | -887.3 |

## CI Regression Gate: **PASSED** (`hybrid_rrf_rerank`)
- All quality, latency, and cost thresholds passed.
