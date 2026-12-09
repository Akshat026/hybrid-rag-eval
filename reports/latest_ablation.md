# Hybrid-Search RAG Ablation Report

- **Timestamp (UTC):** 2026-12-09T13:04:08Z
- **Embedding Backend:** `tfidf` | **Reranker:** `lexical` | **LLM:** `mock` | **k:** `5` | **Split:** `held_out`

| Strategy | Cases | Recall@k (95% CI) | MRR@k (95% CI) | NDCG@k | Context Prec | Context Rec | Faithfulness | Cite Entail | Answer Rel | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` | 64 | 0.906 (0.84-0.96) | 0.866 (0.79-0.93) | 0.845 | 0.745 | 0.796 | 1.000 | 1.000 | 0.451 | 0.6 | 0.8 |
| `sparse_only` | 64 | 0.977 (0.95-1.00) | 0.992 (0.98-1.00) | 0.962 | 0.879 | 0.956 | 1.000 | 1.000 | 0.491 | 0.6 | 0.9 |
| `hybrid_rrf` | 64 | 0.961 (0.93-0.99) | 0.970 (0.93-1.00) | 0.937 | 0.863 | 0.920 | 1.000 | 1.000 | 0.481 | 0.9 | 1.6 |
| `hybrid_rrf_rerank` | 64 | 0.969 (0.94-0.99) | 0.982 (0.95-1.00) | 0.954 | 0.918 | 0.927 | 1.000 | 1.000 | 0.503 | 1.9 | 2.5 |
| `hybrid_parent_doc` | 64 | 0.969 (0.94-0.99) | 0.982 (0.95-1.00) | 0.959 | 0.931 | 0.971 | 1.000 | 1.000 | 0.491 | 2.3 | 2.7 |
| `hybrid_metadata_routed` | 64 | 0.922 (0.87-0.97) | 0.977 (0.94-1.00) | 0.923 | 0.910 | 0.926 | 1.000 | 1.000 | 0.490 | 1.8 | 2.4 |
| `hybrid_mmr_rerank` | 64 | 0.977 (0.95-1.00) | 0.992 (0.98-1.00) | 0.968 | 0.904 | 0.959 | 1.000 | 1.000 | 0.505 | 5.1 | 5.8 |
| `hybrid_hyde_rerank` | 64 | 0.977 (0.95-1.00) | 1.000 (1.00-1.00) | 0.977 | 0.919 | 0.950 | 1.000 | 1.000 | 0.497 | 2.1 | 2.5 |
| `hybrid_multiquery_rerank` | 64 | 0.969 (0.94-0.99) | 0.992 (0.98-1.00) | 0.964 | 0.899 | 0.932 | 1.000 | 1.000 | 0.497 | 2.7 | 3.3 |

## Ablation Lift (`hybrid_rrf_rerank` vs `dense_only`)
- **Recall@5 delta:** `+0.063`
- **MRR@5 delta:** `+0.116`
- **Context Recall delta:** `+0.132`

## Category Breakdown (`hybrid_rrf_rerank`)
| Category | Cases | Recall@k | MRR@k | NDCG@k | Context Rec | Faithfulness | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `conceptual` | 10 | 1.000 | 0.950 | 0.963 | 0.833 | 1.000 | 2.0 |
| `conflicting_stale` | 7 | 0.929 | 1.000 | 0.900 | 0.952 | 1.000 | 2.7 |
| `exact_error_code` | 10 | 1.000 | 1.000 | 1.000 | 0.980 | 1.000 | 2.5 |
| `multi_hop` | 12 | 0.875 | 1.000 | 0.897 | 0.796 | 1.000 | 2.6 |
| `paraphrase` | 13 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.2 |
| `procedural` | 12 | 1.000 | 0.944 | 0.946 | 1.000 | 1.000 | 2.1 |

## Refusal Threshold Calibration (`hybrid_rrf_rerank` — 26 unanswerable / 64 answerable)
- **Recommended `min_score`:** `0.6438` (Refusal F1 `0.889`)

## Baseline Diff (vs `reports/baseline_ablation.json`)
| Strategy | Recall Δ | MRR Δ | NDCG Δ | Ctx Prec Δ | Ctx Rec Δ | Faith Δ | p95 Δ (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` | -0.094 | -0.134 | -0.152 | -0.146 | -0.142 | +0.000 | -232.0 |
| `sparse_only` | -0.003 | -0.008 | -0.022 | -0.044 | -0.011 | +0.000 | -1.5 |
| `hybrid_rrf` | -0.039 | -0.030 | -0.056 | -0.043 | -0.041 | +0.000 | -122.3 |
| `hybrid_rrf_rerank` | -0.010 | -0.018 | -0.030 | -0.007 | -0.064 | +0.000 | -889.1 |

## Embedder Comparison Ablation
| Embedder Backend | Model (`dim`) | Strategy | Cases | Recall@k | MRR@k | NDCG@k | Context Rec | p50 (ms) | p95 (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `huggingface` | `BAAI/bge-small-en-v1.5` (384d) | `hybrid_rrf_rerank` | 64 | 0.977 | 1.000 | 0.975 | 0.975 | 17.8 | 38.0 |
| `huggingface` | `sentence-transformers/all-MiniLM-L6-v2` (384d) | `hybrid_rrf_rerank` | 64 | 0.977 | 1.000 | 0.972 | 0.971 | 11.0 | 20.5 |
| `tfidf` | `hash-512d` (512d) | `hybrid_rrf_rerank` | 64 | 0.969 | 0.982 | 0.954 | 0.927 | 1.9 | 2.9 |

## CI Regression Gate: **PASSED** (`hybrid_rrf_rerank`)
- **Paired MRR diff vs `dense_only`:** `+0.1161` (`95% CI: +0.060..+0.178`)
- All quality, latency, and cost thresholds passed.
