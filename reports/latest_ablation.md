# Hybrid-Search RAG Ablation Report

- **Timestamp (UTC):** 2026-12-09T12:17:06Z
- **Embedding Backend:** `tfidf` | **Reranker:** `lexical` | **LLM:** `mock` | **k:** `5`

| Strategy | Recall@k | MRR@k | NDCG@k | Context Prec | Context Rec | Faithfulness | Answer Rel | p50 (ms) | p95 (ms) | Avg Cost ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` | 0.938 | 0.958 | 0.942 | 0.872 | 0.808 | 1.000 | 0.492 | 1.2 | 1.6 | $0.00000 |
| `sparse_only` | 0.979 | 1.000 | 0.984 | 0.900 | 0.975 | 1.000 | 0.507 | 0.9 | 1.5 | $0.00000 |
| `hybrid_rrf` | 0.979 | 0.979 | 0.969 | 0.874 | 0.925 | 1.000 | 0.502 | 1.4 | 2.1 | $0.00000 |
| `hybrid_rrf_rerank` | 1.000 | 0.979 | 0.978 | 0.886 | 0.967 | 1.000 | 0.510 | 3.6 | 4.7 | $0.00000 |

## Ablation Lift (`hybrid_rrf_rerank` vs `dense_only`)
- **Recall@5 delta:** `+0.062`
- **MRR@5 delta:** `+0.021`
- **Context Recall delta:** `+0.158`

## Category Breakdown (`hybrid_rrf_rerank`)
| Category | Cases | Recall@k | MRR@k | NDCG@k | Context Rec | Faithfulness | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `conceptual` | 9 | 1.000 | 1.000 | 1.000 | 0.933 | 1.000 | 5.0 |
| `exact_error_code` | 8 | 1.000 | 1.000 | 1.000 | 0.975 | 1.000 | 4.3 |
| `procedural` | 7 | 1.000 | 0.929 | 0.926 | 1.000 | 1.000 | 4.0 |

## Baseline Diff (vs `reports/baseline_ablation.json`)
| Strategy | Recall Δ | MRR Δ | NDCG Δ | Ctx Prec Δ | Ctx Rec Δ | Faith Δ | p95 Δ (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` | -0.062 | -0.042 | -0.054 | -0.019 | -0.129 | +0.000 | -231.3 |
| `sparse_only` | +0.000 | +0.000 | +0.000 | -0.023 | +0.008 | +0.000 | -0.9 |
| `hybrid_rrf` | -0.021 | -0.021 | -0.025 | -0.032 | -0.036 | +0.000 | -121.8 |
| `hybrid_rrf_rerank` | +0.021 | -0.021 | -0.005 | -0.039 | -0.025 | +0.000 | -886.9 |

## CI Regression Gate: **PASSED** (`hybrid_rrf_rerank`)
- All quality, latency, and cost thresholds passed.
