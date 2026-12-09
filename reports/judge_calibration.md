## LLM Judge Calibration (50 Human-Labeled Cases)

- **Judge Backend**: `entailment-heuristic-offline` (fallbacks: `50/50`, threshold: `0.60`)
- **Judge Faithfulness**: agreement `0.920` | F1 `0.920` | Cohen's κ `0.840` | MAE `0.080`
- **Heuristic Baseline**: agreement `0.860` | F1 `0.873` | Cohen's κ `0.718`
- **Answer Relevance**: agreement `0.140` | MAE `0.597`
- **Confusion Matrix**: TP=23, FP=1, FN=3, TN=23

| Failure / Grounding Slice | Cases | Judge Accuracy | Heuristic Accuracy |
|---|---:|---:|---:|
| `fabricated_flag` | 3 | 1.000 | 1.000 |
| `grounded` | 26 | 0.885 | 0.923 |
| `irrelevant` | 2 | 1.000 | 1.000 |
| `swapped_concept` | 4 | 0.750 | 0.750 |
| `unsupported_claim` | 7 | 1.000 | 1.000 |
| `wrong_number` | 8 | 1.000 | 0.500 |
