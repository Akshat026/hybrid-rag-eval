"""Evaluation metrics, 4-way ablation benchmark runner, and CI regression gate."""

from hybrid_rag.evaluation.judge import JudgeScore, LLMJudge
from hybrid_rag.evaluation.metrics import (
    compute_answer_relevance,
    compute_context_precision,
    compute_context_recall,
    compute_faithfulness,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    section_hit_at_k,
)
from hybrid_rag.evaluation.runner import (
    check_regression_gate,
    compute_baseline_diffs,
    load_golden_dataset,
    render_ablation_markdown,
    run_ablation_suite,
)
from hybrid_rag.evaluation.tuner import TuningTrial, sweep_hyperparameters

__all__ = [
    "JudgeScore",
    "LLMJudge",
    "TuningTrial",
    "check_regression_gate",
    "compute_answer_relevance",
    "compute_baseline_diffs",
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
    "section_hit_at_k",
    "sweep_hyperparameters",
]
