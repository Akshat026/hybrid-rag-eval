"""4-way ablation benchmark runner and CI regression gate validator."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import yaml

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
from hybrid_rag.models import (
    AblationReport,
    CaseEvalResult,
    GateCheckResult,
    GoldenCase,
    QueryRequest,
    RetrievalStrategy,
    StrategySummary,
)
from hybrid_rag.retrieval.pipeline import HybridRAGPipeline


ALL_STRATEGIES: tuple[RetrievalStrategy, ...] = (
    "dense_only",
    "sparse_only",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
)


def load_golden_dataset(path: str | Path) -> list[GoldenCase]:
    """Load golden evaluation cases from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [GoldenCase.model_validate(item) for item in raw]


def evaluate_strategy(
    pipeline: HybridRAGPipeline,
    cases: list[GoldenCase],
    strategy: RetrievalStrategy,
    top_k: int = 5,
) -> StrategySummary:
    """Evaluate a single retrieval strategy across all golden cases."""
    case_results: list[CaseEvalResult] = []
    latencies: list[float] = []
    costs: list[float] = []

    for case in cases:
        resp = pipeline.query(
            QueryRequest(
                query=case.query,
                strategy=strategy,
                top_k=top_k,
                use_cache=False,  # Measure true uncached retrieval + generation quality
            )
        )
        retrieved_doc_ids = [rc.chunk.doc_id for rc in resp.retrieved_chunks]

        r_k = recall_at_k(retrieved_doc_ids, case.expected_doc_ids, k=top_k)
        p_k = precision_at_k(retrieved_doc_ids, case.expected_doc_ids, k=top_k)
        mrr = mrr_at_k(retrieved_doc_ids, case.expected_doc_ids, k=top_k)
        ndcg = ndcg_at_k(retrieved_doc_ids, case.expected_doc_ids, k=top_k)
        ctx_prec = compute_context_precision(resp.retrieved_chunks, case.expected_doc_ids, case.expected_keywords)
        ctx_rec = compute_context_recall(resp.retrieved_chunks, case.expected_keywords)
        faith = compute_faithfulness(resp.answer, resp.retrieved_chunks, embedder=pipeline.embedder)
        ans_rel = compute_answer_relevance(
            case.query,
            resp.answer,
            case.reference_answer,
            embedder=pipeline.embedder,
        )

        latencies.append(resp.latency.total_ms)
        costs.append(resp.estimated_cost_usd)

        case_results.append(
            CaseEvalResult(
                case_id=case.case_id,
                category=case.category,
                query=case.query,
                recall_at_k=r_k,
                precision_at_k=p_k,
                mrr_at_k=mrr,
                ndcg_at_k=ndcg,
                context_precision=ctx_prec,
                context_recall=ctx_rec,
                faithfulness=faith,
                answer_relevance=ans_rel,
                latency_ms=round(resp.latency.total_ms, 2),
                cost_usd=resp.estimated_cost_usd,
                retrieved_doc_ids=retrieved_doc_ids,
                answer_preview=resp.answer[:200],
            )
        )

    n = max(len(case_results), 1)
    return StrategySummary(
        strategy=strategy,
        num_cases=len(case_results),
        recall_at_k=round(sum(c.recall_at_k for c in case_results) / n, 4),
        precision_at_k=round(sum(c.precision_at_k for c in case_results) / n, 4),
        mrr_at_k=round(sum(c.mrr_at_k for c in case_results) / n, 4),
        ndcg_at_k=round(sum(c.ndcg_at_k for c in case_results) / n, 4),
        context_precision=round(sum(c.context_precision for c in case_results) / n, 4),
        context_recall=round(sum(c.context_recall for c in case_results) / n, 4),
        faithfulness=round(sum(c.faithfulness for c in case_results) / n, 4),
        answer_relevance=round(sum(c.answer_relevance for c in case_results) / n, 4),
        p50_latency_ms=round(float(np.percentile(latencies, 50)) if latencies else 0.0, 2),
        p95_latency_ms=round(float(np.percentile(latencies, 95)) if latencies else 0.0, 2),
        avg_cost_usd=round(sum(costs) / n, 6),
        cases=case_results,
    )


def check_regression_gate(
    report: AblationReport,
    thresholds_path: str | Path,
) -> GateCheckResult:
    """Validate report metrics against YAML CI regression thresholds."""
    cfg = yaml.safe_load(Path(thresholds_path).read_text(encoding="utf-8"))
    target_strategy: RetrievalStrategy = cfg.get("default_strategy", "hybrid_rrf_rerank")
    thresholds = cfg.get("thresholds", {})
    require_beat_dense = bool(cfg.get("require_hybrid_beats_dense_mrr", True))

    by_strat = {s.strategy: s for s in report.summaries}
    target = by_strat.get(target_strategy)
    failures: list[str] = []

    if target is None:
        failures.append(f"Target strategy '{target_strategy}' missing from ablation report.")
        return GateCheckResult(
            passed=False,
            failures=failures,
            checked_strategy=target_strategy,
            thresholds_applied=dict(thresholds),
        )

    min_checks = [
        ("min_recall_at_k", target.recall_at_k, "Recall@k"),
        ("min_mrr_at_k", target.mrr_at_k, "MRR@k"),
        ("min_ndcg_at_k", target.ndcg_at_k, "NDCG@k"),
        ("min_context_precision", target.context_precision, "Context Precision"),
        ("min_context_recall", target.context_recall, "Context Recall"),
        ("min_faithfulness", target.faithfulness, "Faithfulness"),
        ("min_answer_relevance", target.answer_relevance, "Answer Relevance"),
    ]
    for key, actual, label in min_checks:
        if key in thresholds and actual < float(thresholds[key]):
            failures.append(f"{label} {actual:.4f} < threshold {float(thresholds[key]):.4f}")

    if "max_p95_latency_ms" in thresholds and target.p95_latency_ms > float(thresholds["max_p95_latency_ms"]):
        failures.append(
            f"p95 latency {target.p95_latency_ms:.1f}ms > max {float(thresholds['max_p95_latency_ms']):.1f}ms"
        )
    if "max_avg_cost_usd" in thresholds and target.avg_cost_usd > float(thresholds["max_avg_cost_usd"]):
        failures.append(
            f"avg cost ${target.avg_cost_usd:.6f} > max ${float(thresholds['max_avg_cost_usd']):.6f}"
        )

    if require_beat_dense and "dense_only" in by_strat:
        dense = by_strat["dense_only"]
        if target.mrr_at_k < dense.mrr_at_k:
            failures.append(
                f"{target_strategy} MRR@k ({target.mrr_at_k:.4f}) regressed below dense_only ({dense.mrr_at_k:.4f})"
            )

    applied = dict(thresholds)
    applied["require_hybrid_beats_dense_mrr"] = require_beat_dense
    return GateCheckResult(
        passed=len(failures) == 0,
        failures=failures,
        checked_strategy=target_strategy,
        thresholds_applied=applied,
    )


def render_ablation_markdown(report: AblationReport) -> str:
    """Format an AblationReport as a GitHub-flavored Markdown comparison table."""
    lines = [
        "# Hybrid-Search RAG Ablation Report",
        "",
        f"- **Timestamp (UTC):** {report.timestamp_utc}",
        f"- **Embedding Backend:** `{report.embedding_backend}` | **Reranker:** `{report.reranker_backend}` | **LLM:** `{report.llm_provider}` | **k:** `{report.top_k}`",
        "",
        "| Strategy | Recall@k | MRR@k | NDCG@k | Context Prec | Context Rec | Faithfulness | Answer Rel | p50 (ms) | p95 (ms) | Avg Cost ($) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for s in report.summaries:
        lines.append(
            f"| `{s.strategy}` | {s.recall_at_k:.3f} | {s.mrr_at_k:.3f} | {s.ndcg_at_k:.3f} | "
            f"{s.context_precision:.3f} | {s.context_recall:.3f} | {s.faithfulness:.3f} | "
            f"{s.answer_relevance:.3f} | {s.p50_latency_ms:.1f} | {s.p95_latency_ms:.1f} | ${s.avg_cost_usd:.5f} |"
        )

    by_strat = {s.strategy: s for s in report.summaries}
    if "dense_only" in by_strat and "hybrid_rrf_rerank" in by_strat:
        d = by_strat["dense_only"]
        h = by_strat["hybrid_rrf_rerank"]
        lines.extend([
            "",
            "## Ablation Lift (`hybrid_rrf_rerank` vs `dense_only`)",
            f"- **Recall@{report.top_k} delta:** `{h.recall_at_k - d.recall_at_k:+.3f}`",
            f"- **MRR@{report.top_k} delta:** `{h.mrr_at_k - d.mrr_at_k:+.3f}`",
            f"- **Context Recall delta:** `{h.context_recall - d.context_recall:+.3f}`",
        ])

    if report.gate_check is not None:
        status = "PASSED" if report.gate_check.passed else "FAILED"
        lines.extend(["", f"## CI Regression Gate: **{status}** (`{report.gate_check.checked_strategy}`)"])
        if report.gate_check.failures:
            for fail in report.gate_check.failures:
                lines.append(f"- [FAIL] {fail}")
        else:
            lines.append("- All quality, latency, and cost thresholds passed.")

    return "\n".join(lines) + "\n"


def run_ablation_suite(
    pipeline: HybridRAGPipeline,
    cases: list[GoldenCase] | None = None,
    strategies: tuple[RetrievalStrategy, ...] = ALL_STRATEGIES,
    top_k: int | None = None,
    save_reports: bool = True,
) -> AblationReport:
    """Run the ablation suite, check CI thresholds, and optionally persist reports."""
    pipeline.ensure_corpus_loaded()
    eval_cases = cases or load_golden_dataset(pipeline.settings.golden_dataset_path)
    k = top_k or pipeline.settings.top_k

    summaries = [evaluate_strategy(pipeline, eval_cases, strat, top_k=k) for strat in strategies]
    report = AblationReport(
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        embedding_backend=pipeline.settings.embedding_backend,
        reranker_backend=pipeline.settings.reranker_backend,
        llm_provider=pipeline.settings.llm_provider,
        top_k=k,
        summaries=summaries,
    )

    thresholds_path = Path(pipeline.settings.thresholds_path)
    if thresholds_path.exists():
        report.gate_check = check_regression_gate(report, thresholds_path)

    if save_reports:
        reports_dir = Path(pipeline.settings.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "latest_ablation.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        (reports_dir / "latest_ablation.md").write_text(render_ablation_markdown(report), encoding="utf-8")

    return report
