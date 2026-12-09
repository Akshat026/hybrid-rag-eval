"""4-way ablation benchmark runner and CI regression gate validator."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from hybrid_rag.evaluation.judge import LLMJudge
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
from hybrid_rag.models import (
    AblationReport,
    BaselineDiff,
    CaseEvalResult,
    CategorySummary,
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


def _avg(values: list[float]) -> float:
    return round(sum(values) / max(len(values), 1), 4)


def _summarize_category(category: str, items: list[CaseEvalResult]) -> CategorySummary:
    lats = [c.latency_ms for c in items]
    return CategorySummary(
        category=category,
        num_cases=len(items),
        recall_at_k=_avg([c.recall_at_k for c in items]),
        mrr_at_k=_avg([c.mrr_at_k for c in items]),
        ndcg_at_k=_avg([c.ndcg_at_k for c in items]),
        context_precision=_avg([c.context_precision for c in items]),
        context_recall=_avg([c.context_recall for c in items]),
        faithfulness=_avg([c.faithfulness for c in items]),
        answer_relevance=_avg([c.answer_relevance for c in items]),
        p50_latency_ms=round(float(np.percentile(lats, 50)) if lats else 0.0, 2),
        p95_latency_ms=round(float(np.percentile(lats, 95)) if lats else 0.0, 2),
    )


def evaluate_strategy(
    pipeline: HybridRAGPipeline,
    cases: list[GoldenCase],
    strategy: RetrievalStrategy,
    top_k: int = 5,
    judge: LLMJudge | None = None,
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

        if case.unanswerable:
            refused = bool(
                resp.insufficient_context
                or "insufficient" in resp.answer.lower()
                or "not contain" in resp.answer.lower()
                or "not covered" in resp.answer.lower()
            )
            r_k = 1.0 if refused else 0.0
            p_k = r_k
            mrr = r_k
            ndcg = r_k
            ctx_prec = r_k
            ctx_rec = r_k
            faith = 1.0 if refused else 0.0
            ans_rel = 1.0 if refused else 0.0
            sec_hit = None
        else:
            refused = None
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
            if judge is not None:
                judged = judge.score(
                    query=case.query,
                    answer=resp.answer,
                    reference_answer=case.reference_answer,
                    chunks=resp.retrieved_chunks,
                    fallback_faithfulness=faith,
                    fallback_relevance=ans_rel,
                )
                faith = judged.faithfulness
                ans_rel = judged.answer_relevance
            sec_hit = section_hit_at_k(resp.retrieved_chunks, case.expected_sections, k=top_k)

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
                section_hit_at_k=sec_hit,
                unanswerable=case.unanswerable,
                refused_correctly=refused,
            )
        )

    answerable = [c for c in case_results if not c.unanswerable]
    score_pool = answerable or case_results
    unanswerable = [c for c in case_results if c.unanswerable]
    sec_scores = [c.section_hit_at_k for c in answerable if c.section_hit_at_k is not None]

    by_cat_groups: dict[str, list[CaseEvalResult]] = defaultdict(list)
    for item in answerable:
        by_cat_groups[item.category].append(item)
    by_category = {cat: _summarize_category(cat, items) for cat, items in sorted(by_cat_groups.items())}

    n_all = max(len(case_results), 1)
    return StrategySummary(
        strategy=strategy,
        num_cases=len(score_pool),
        recall_at_k=_avg([c.recall_at_k for c in score_pool]),
        precision_at_k=_avg([c.precision_at_k for c in score_pool]),
        mrr_at_k=_avg([c.mrr_at_k for c in score_pool]),
        ndcg_at_k=_avg([c.ndcg_at_k for c in score_pool]),
        context_precision=_avg([c.context_precision for c in score_pool]),
        context_recall=_avg([c.context_recall for c in score_pool]),
        faithfulness=_avg([c.faithfulness for c in score_pool]),
        answer_relevance=_avg([c.answer_relevance for c in score_pool]),
        p50_latency_ms=round(float(np.percentile(latencies, 50)) if latencies else 0.0, 2),
        p95_latency_ms=round(float(np.percentile(latencies, 95)) if latencies else 0.0, 2),
        avg_cost_usd=round(sum(costs) / n_all, 6),
        section_hit_rate=_avg(sec_scores) if sec_scores else None,
        refusal_accuracy=_avg([1.0 if c.refused_correctly else 0.0 for c in unanswerable]) if unanswerable else None,
        by_category=by_category,
        cases=case_results,
    )


def compute_baseline_diffs(report: AblationReport, baseline_path: str | Path) -> list[BaselineDiff]:
    """Compare report strategy metrics against a saved baseline AblationReport."""
    path = Path(baseline_path)
    if not path.exists():
        return []
    try:
        baseline = AblationReport.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return []

    base_by_strat = {s.strategy: s for s in baseline.summaries}
    diffs: list[BaselineDiff] = []
    for cur in report.summaries:
        base = base_by_strat.get(cur.strategy)
        if base is None:
            continue
        diffs.append(
            BaselineDiff(
                strategy=cur.strategy,
                recall_delta=round(cur.recall_at_k - base.recall_at_k, 4),
                mrr_delta=round(cur.mrr_at_k - base.mrr_at_k, 4),
                ndcg_delta=round(cur.ndcg_at_k - base.ndcg_at_k, 4),
                context_precision_delta=round(cur.context_precision - base.context_precision, 4),
                context_recall_delta=round(cur.context_recall - base.context_recall, 4),
                faithfulness_delta=round(cur.faithfulness - base.faithfulness, 4),
                answer_relevance_delta=round(cur.answer_relevance - base.answer_relevance, 4),
                p95_latency_delta_ms=round(cur.p95_latency_ms - base.p95_latency_ms, 2),
            )
        )
    return diffs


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

    target_sum = by_strat.get("hybrid_rrf_rerank") or (report.summaries[0] if report.summaries else None)
    if target_sum and target_sum.by_category:
        lines.extend([
            "",
            f"## Category Breakdown (`{target_sum.strategy}`)",
            "| Category | Cases | Recall@k | MRR@k | NDCG@k | Context Rec | Faithfulness | p95 (ms) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for cat_sum in target_sum.by_category.values():
            lines.append(
                f"| `{cat_sum.category}` | {cat_sum.num_cases} | {cat_sum.recall_at_k:.3f} | "
                f"{cat_sum.mrr_at_k:.3f} | {cat_sum.ndcg_at_k:.3f} | {cat_sum.context_recall:.3f} | "
                f"{cat_sum.faithfulness:.3f} | {cat_sum.p95_latency_ms:.1f} |"
            )

    if report.baseline_diffs:
        lines.extend([
            "",
            "## Baseline Diff (vs `reports/baseline_ablation.json`)",
            "| Strategy | Recall Δ | MRR Δ | NDCG Δ | Ctx Prec Δ | Ctx Rec Δ | Faith Δ | p95 Δ (ms) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for diff in report.baseline_diffs:
            lines.append(
                f"| `{diff.strategy}` | {diff.recall_delta:+.3f} | {diff.mrr_delta:+.3f} | "
                f"{diff.ndcg_delta:+.3f} | {diff.context_precision_delta:+.3f} | {diff.context_recall_delta:+.3f} | "
                f"{diff.faithfulness_delta:+.3f} | {diff.p95_latency_delta_ms:+.1f} |"
            )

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
    use_llm_judge: bool = False,
) -> AblationReport:
    """Run the ablation suite, check CI thresholds, diff baseline, and optionally persist reports."""
    pipeline.ensure_corpus_loaded()
    eval_cases = cases or load_golden_dataset(pipeline.settings.golden_dataset_path)
    k = top_k or pipeline.settings.top_k
    judge = LLMJudge(pipeline.llm) if use_llm_judge else None

    summaries = [evaluate_strategy(pipeline, eval_cases, strat, top_k=k, judge=judge) for strat in strategies]
    report = AblationReport(
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        embedding_backend=pipeline.settings.embedding_backend,
        reranker_backend=pipeline.settings.reranker_backend,
        llm_provider=pipeline.settings.llm_provider,
        top_k=k,
        summaries=summaries,
    )

    baseline_path = Path(pipeline.settings.reports_dir) / "baseline_ablation.json"
    report.baseline_diffs = compute_baseline_diffs(report, baseline_path)

    thresholds_path = Path(pipeline.settings.thresholds_path)
    if thresholds_path.exists():
        report.gate_check = check_regression_gate(report, thresholds_path)

    if save_reports:
        reports_dir = Path(pipeline.settings.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "latest_ablation.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        (reports_dir / "latest_ablation.md").write_text(render_ablation_markdown(report), encoding="utf-8")

    return report
