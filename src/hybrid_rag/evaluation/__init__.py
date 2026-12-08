"""Evaluation metrics, 4-way ablation benchmark runner, and CI regression gate."""

from hybrid_rag.evaluation.metrics import (
    compute_answer_relevance,
    compute_context_precision,
    compute_context_recall,
    compute_faithfulness,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from hybrid_rag.evaluation.runner import (
    check_regression_gate,
    load_golden_dataset,
    render_ablation_markdown,
    run_ablation_suite,
)

__all__ = [
    "check_regression_gate",
    "compute_answer_relevance",
    "compute_context_precision",
    "compute_context_recall",
    "compute_faithfulness",
    "load_golden_dataset",
    "mrr_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "render_ablation_markdown",
    "run_ablation_suite",
]
