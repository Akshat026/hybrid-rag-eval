"""4-way ablation benchmark runner and CI regression gate validator."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

from hybrid_rag.config import Settings
from hybrid_rag.evaluation.judge import LLMJudge
from hybrid_rag.evaluation.metrics import (
    bootstrap_ci,
    compute_answer_relevance,
    compute_context_precision,
    compute_context_recall,
    compute_faithfulness,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap_diff,
    precision_at_k,
    recall_at_k,
    section_hit_at_k,
)
from hybrid_rag.ingestion import load_corpus_directory
from hybrid_rag.models import (
    AblationReport,
    BaselineDiff,
    CaseEvalResult,
    CategorySummary,
    ConfidenceInterval,
    EmbedderAblationRow,
    GateCheckResult,
    GoldenCase,
    QueryRequest,
    RefusalCalibration,
    RefusalCurvePoint,
    RetrievalStrategy,
    StrategySummary,
)
from hybrid_rag.retrieval.pipeline import HybridRAGPipeline

CORE_STRATEGIES: tuple[RetrievalStrategy, ...] = (
    "dense_only",
    "sparse_only",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
)

ALL_STRATEGIES: tuple[RetrievalStrategy, ...] = (
    "dense_only",
    "sparse_only",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
    "hybrid_parent_doc",
    "hybrid_metadata_routed",
    "hybrid_mmr_rerank",
    "hybrid_hyde_rerank",
    "hybrid_multiquery_rerank",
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

        top_score = round(float(resp.retrieved_chunks[0].final_score), 6) if resp.retrieved_chunks else 0.0

        case_results.append(
            CaseEvalResult(
                case_id=case.case_id,
                category=case.category,
                split=case.split,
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
                top_score=top_score,
                section_hit_at_k=sec_hit,
                unanswerable=case.unanswerable,
                refused_correctly=refused,
                citation_entailment_rate=resp.citation_entailment_rate,
            )
        )

    answerable = [c for c in case_results if not c.unanswerable]
    score_pool = answerable or case_results
    unanswerable = [c for c in case_results if c.unanswerable]
    sec_scores = [c.section_hit_at_k for c in answerable if c.section_hit_at_k is not None]
    entail_rates = [c.citation_entailment_rate for c in score_pool if c.citation_entailment_rate is not None]

    by_cat_groups: dict[str, list[CaseEvalResult]] = defaultdict(list)
    for item in answerable:
        by_cat_groups[item.category].append(item)
    by_category = {cat: _summarize_category(cat, items) for cat, items in sorted(by_cat_groups.items())}

    ci_metrics: dict[str, list[float]] = {
        "recall_at_k": [c.recall_at_k for c in score_pool],
        "mrr_at_k": [c.mrr_at_k for c in score_pool],
        "ndcg_at_k": [c.ndcg_at_k for c in score_pool],
        "context_recall": [c.context_recall for c in score_pool],
        "faithfulness": [c.faithfulness for c in score_pool],
    }
    if unanswerable:
        ci_metrics["refusal_accuracy"] = [1.0 if c.refused_correctly else 0.0 for c in unanswerable]

    confidence_intervals: dict[str, ConfidenceInterval] = {}
    for metric_name, vals in ci_metrics.items():
        m, low, high = bootstrap_ci(vals)
        confidence_intervals[metric_name] = ConfidenceInterval(mean=m, ci_low=low, ci_high=high, n=len(vals))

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
        citation_entailment_rate=_avg(entail_rates) if entail_rates else None,
        confidence_intervals=confidence_intervals,
        by_category=by_category,
        cases=case_results,
    )


def calibrate_refusal_threshold(summary: StrategySummary) -> RefusalCalibration | None:
    """Sweep score thresholds on answerable vs unanswerable cases to build a refusal P/R curve."""
    answerable = [c for c in summary.cases if not c.unanswerable]
    unanswerable = [c for c in summary.cases if c.unanswerable]
    if not answerable or not unanswerable:
        return None

    all_scores = sorted({c.top_score for c in summary.cases})
    lo = min(all_scores)
    hi = max(all_scores) + 0.01
    grid = sorted({round(float(x), 4) for x in np.linspace(lo, hi, num=min(20, max(5, len(all_scores) + 2)))})

    curve: list[RefusalCurvePoint] = []
    best_pt: RefusalCurvePoint | None = None

    for thresh in grid:
        tp = sum(1 for c in unanswerable if c.top_score < thresh)
        fp = sum(1 for c in answerable if c.top_score < thresh)
        fn = len(unanswerable) - tp

        prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        frr = fp / len(answerable)

        pt = RefusalCurvePoint(
            threshold=thresh,
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1=round(f1, 4),
            false_refusal_rate=round(frr, 4),
        )
        curve.append(pt)
        if best_pt is None or (pt.f1, -pt.false_refusal_rate) > (best_pt.f1, -best_pt.false_refusal_rate):
            best_pt = pt

    assert best_pt is not None
    return RefusalCalibration(
        strategy=summary.strategy,
        best_threshold=best_pt.threshold,
        best_f1=best_pt.f1,
        unanswerable_count=len(unanswerable),
        answerable_count=len(answerable),
        curve=curve,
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
    """Validate report metrics against YAML CI thresholds with optional bootstrap significance gating."""
    cfg = yaml.safe_load(Path(thresholds_path).read_text(encoding="utf-8"))
    target_strategy: RetrievalStrategy = cfg.get("default_strategy", "hybrid_rrf_rerank")
    thresholds = cfg.get("thresholds", {})
    require_beat_dense = bool(cfg.get("require_hybrid_beats_dense_mrr", True))
    stat_sig_gate = bool(cfg.get("require_statistically_significant_regression", False))

    by_strat = {s.strategy: s for s in report.summaries}
    target = by_strat.get(target_strategy)
    failures: list[str] = []
    notes: list[str] = []

    if target is None:
        failures.append(f"Target strategy '{target_strategy}' missing from ablation report.")
        return GateCheckResult(
            passed=False,
            failures=failures,
            checked_strategy=target_strategy,
            thresholds_applied=dict(thresholds),
        )

    min_checks = [
        ("min_recall_at_k", "recall_at_k", target.recall_at_k, "Recall@k"),
        ("min_mrr_at_k", "mrr_at_k", target.mrr_at_k, "MRR@k"),
        ("min_ndcg_at_k", "ndcg_at_k", target.ndcg_at_k, "NDCG@k"),
        ("min_context_precision", "context_precision", target.context_precision, "Context Precision"),
        ("min_context_recall", "context_recall", target.context_recall, "Context Recall"),
        ("min_faithfulness", "faithfulness", target.faithfulness, "Faithfulness"),
        ("min_answer_relevance", "answer_relevance", target.answer_relevance, "Answer Relevance"),
    ]
    for cfg_key, metric_key, actual, label in min_checks:
        if cfg_key not in thresholds:
            continue
        req = float(thresholds[cfg_key])
        ci = target.confidence_intervals.get(metric_key)
        if actual < req:
            ci_str = f" [95% CI: {ci.ci_low:.3f}..{ci.ci_high:.3f}]" if ci else ""
            if stat_sig_gate and ci is not None and ci.ci_high >= req:
                notes.append(f"{label} {actual:.4f}{ci_str} overlaps threshold {req:.4f} within 95% CI")
            else:
                failures.append(f"{label} {actual:.4f}{ci_str} < threshold {req:.4f}")

    if "max_p95_latency_ms" in thresholds and target.p95_latency_ms > float(thresholds["max_p95_latency_ms"]):
        failures.append(
            f"p95 latency {target.p95_latency_ms:.1f}ms > max {float(thresholds['max_p95_latency_ms']):.1f}ms"
        )
    if "max_avg_cost_usd" in thresholds and target.avg_cost_usd > float(thresholds["max_avg_cost_usd"]):
        failures.append(
            f"avg cost ${target.avg_cost_usd:.6f} > max ${float(thresholds['max_avg_cost_usd']):.6f}"
        )

    mrr_diff_ci: ConfidenceInterval | None = None
    mrr_p_val: float | None = None
    if "dense_only" in by_strat:
        dense = by_strat["dense_only"]
        t_ans = [c.mrr_at_k for c in target.cases if not c.unanswerable]
        d_ans = [c.mrr_at_k for c in dense.cases if not c.unanswerable]
        if t_ans and d_ans:
            diff_mean, diff_lo, diff_hi, p_non_neg = paired_bootstrap_diff(t_ans, d_ans)
            mrr_diff_ci = ConfidenceInterval(mean=diff_mean, ci_low=diff_lo, ci_high=diff_hi, n=min(len(t_ans), len(d_ans)))
            mrr_p_val = p_non_neg

        if require_beat_dense and target.mrr_at_k < dense.mrr_at_k:
            if stat_sig_gate and mrr_diff_ci is not None and mrr_diff_ci.ci_high >= 0.0:
                notes.append(
                    f"{target_strategy} vs dense_only MRR diff {mrr_diff_ci.mean:+.4f} "
                    f"[95% CI: {mrr_diff_ci.ci_low:+.3f}..{mrr_diff_ci.ci_high:+.3f}] is not statistically significant"
                )
            else:
                failures.append(
                    f"{target_strategy} MRR@k ({target.mrr_at_k:.4f}) regressed below dense_only ({dense.mrr_at_k:.4f})"
                )

    applied = dict(thresholds)
    applied["require_hybrid_beats_dense_mrr"] = require_beat_dense
    applied["require_statistically_significant_regression"] = stat_sig_gate
    return GateCheckResult(
        passed=len(failures) == 0,
        failures=failures,
        notes=notes,
        checked_strategy=target_strategy,
        mrr_diff_vs_dense=mrr_diff_ci,
        mrr_p_value_vs_dense=mrr_p_val,
        thresholds_applied=applied,
    )


def render_ablation_markdown(report: AblationReport) -> str:
    """Format an AblationReport as a GitHub-flavored Markdown comparison table."""
    lines = [
        "# Hybrid-Search RAG Ablation Report",
        "",
        f"- **Timestamp (UTC):** {report.timestamp_utc}",
        f"- **Embedding Backend:** `{report.embedding_backend}` | **Reranker:** `{report.reranker_backend}` | **LLM:** `{report.llm_provider}` | **k:** `{report.top_k}` | **Split:** `{report.split}`",
        "",
        "| Strategy | Cases | Recall@k (95% CI) | MRR@k (95% CI) | NDCG@k | Context Prec | Context Rec | Faithfulness | Cite Entail | Answer Rel | p50 (ms) | p95 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for s in report.summaries:
        r_ci = s.confidence_intervals.get("recall_at_k")
        m_ci = s.confidence_intervals.get("mrr_at_k")
        r_str = f"{s.recall_at_k:.3f} ({r_ci.ci_low:.2f}-{r_ci.ci_high:.2f})" if r_ci else f"{s.recall_at_k:.3f}"
        m_str = f"{s.mrr_at_k:.3f} ({m_ci.ci_low:.2f}-{m_ci.ci_high:.2f})" if m_ci else f"{s.mrr_at_k:.3f}"
        ent_str = f"{s.citation_entailment_rate:.3f}" if s.citation_entailment_rate is not None else "—"
        lines.append(
            f"| `{s.strategy}` | {s.num_cases} | {r_str} | {m_str} | {s.ndcg_at_k:.3f} | "
            f"{s.context_precision:.3f} | {s.context_recall:.3f} | {s.faithfulness:.3f} | "
            f"{ent_str} | {s.answer_relevance:.3f} | {s.p50_latency_ms:.1f} | {s.p95_latency_ms:.1f} |"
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

    if report.refusal_calibration is not None:
        rc = report.refusal_calibration
        lines.extend([
            "",
            f"## Refusal Threshold Calibration (`{rc.strategy}` — {rc.unanswerable_count} unanswerable / {rc.answerable_count} answerable)",
            f"- **Recommended `min_score`:** `{rc.best_threshold:.4f}` (Refusal F1 `{rc.best_f1:.3f}`)",
        ])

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

    if report.embedder_comparison:
        lines.extend([
            "",
            "## Embedder Comparison Ablation",
            "| Embedder Backend | Model (`dim`) | Strategy | Cases | Recall@k | MRR@k | NDCG@k | Context Rec | p50 (ms) | p95 (ms) |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in report.embedder_comparison:
            lines.append(
                f"| `{row.embedding_backend}` | `{row.embedding_model}` ({row.embedding_dim}d) | "
                f"`{row.strategy}` | {row.num_cases} | {row.recall_at_k:.3f} | {row.mrr_at_k:.3f} | "
                f"{row.ndcg_at_k:.3f} | {row.context_recall:.3f} | {row.p50_latency_ms:.1f} | {row.p95_latency_ms:.1f} |"
            )

    if report.gate_check is not None:
        status = "PASSED" if report.gate_check.passed else "FAILED"
        lines.extend(["", f"## CI Regression Gate: **{status}** (`{report.gate_check.checked_strategy}`)"])
        if report.gate_check.mrr_diff_vs_dense is not None:
            mc = report.gate_check.mrr_diff_vs_dense
            lines.append(f"- **Paired MRR diff vs `dense_only`:** `{mc.mean:+.4f}` (`95% CI: {mc.ci_low:+.3f}..{mc.ci_high:+.3f}`)")
        for note in report.gate_check.notes:
            lines.append(f"- [NOTE] {note}")
        if report.gate_check.failures:
            for fail in report.gate_check.failures:
                lines.append(f"- [FAIL] {fail}")
        else:
            lines.append("- All quality, latency, and cost thresholds passed.")

    return "\n".join(lines) + "\n"


def compare_embedders(
    base_settings: Settings,
    embedder_specs: Sequence[tuple[str, str]],
    cases: list[GoldenCase],
    strategy: RetrievalStrategy = "hybrid_rrf_rerank",
    top_k: int = 5,
) -> list[EmbedderAblationRow]:
    """Benchmark multiple (embedding_backend, embedding_model) pairs side-by-side on the same corpus/cases."""
    docs = load_corpus_directory(base_settings.corpus_dir)
    rows: list[EmbedderAblationRow] = []
    for backend, model_name in embedder_specs:
        cfg = base_settings.model_copy(
            update={
                "embedding_backend": backend,
                "embedding_model": model_name,
                "qdrant_path": ":memory:",
                "fts5_db_path": ":memory:",
                "cache_db_path": ":memory:",
                "cache_enabled": False,
            }
        )
        pipe = HybridRAGPipeline(settings=cfg)
        pipe.ingest_documents(docs, rebuild=True)
        summary = evaluate_strategy(pipe, cases, strategy=strategy, top_k=top_k)
        rows.append(
            EmbedderAblationRow(
                embedding_backend=backend,
                embedding_model=model_name,
                embedding_dim=pipe.embedder.dimension,
                strategy=strategy,
                num_cases=summary.num_cases,
                recall_at_k=summary.recall_at_k,
                mrr_at_k=summary.mrr_at_k,
                ndcg_at_k=summary.ndcg_at_k,
                context_recall=summary.context_recall,
                p50_latency_ms=summary.p50_latency_ms,
                p95_latency_ms=summary.p95_latency_ms,
            )
        )
    return rows


def run_ablation_suite(
    pipeline: HybridRAGPipeline,
    cases: list[GoldenCase] | None = None,
    strategies: tuple[RetrievalStrategy, ...] = ALL_STRATEGIES,
    top_k: int | None = None,
    save_reports: bool = True,
    use_llm_judge: bool = False,
    split: Literal["all", "tune", "held_out"] = "all",
    compare_embedder_specs: Sequence[tuple[str, str]] | None = None,
) -> AblationReport:
    """Run the ablation suite, calibrate refusal curve, check CI thresholds, and optionally persist reports."""
    pipeline.ensure_corpus_loaded()
    eval_cases = cases or load_golden_dataset(pipeline.settings.golden_dataset_path)
    if split != "all":
        filtered = [c for c in eval_cases if c.split == split]
        if filtered:
            eval_cases = filtered
    k = top_k or pipeline.settings.top_k
    judge = LLMJudge(pipeline.llm) if use_llm_judge else None

    summaries = [evaluate_strategy(pipeline, eval_cases, strat, top_k=k, judge=judge) for strat in strategies]
    by_strat = {s.strategy: s for s in summaries}
    cal_target = by_strat.get("hybrid_rrf_rerank") or (summaries[0] if summaries else None)
    refusal_cal = calibrate_refusal_threshold(cal_target) if cal_target is not None else None

    emb_rows: list[EmbedderAblationRow] = []
    if compare_embedder_specs:
        emb_rows = compare_embedders(
            pipeline.settings,
            embedder_specs=compare_embedder_specs,
            cases=eval_cases,
            strategy="hybrid_rrf_rerank",
            top_k=k,
        )

    report = AblationReport(
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        embedding_backend=pipeline.settings.embedding_backend,
        embedding_model=pipeline.settings.embedding_model,
        reranker_backend=pipeline.settings.reranker_backend,
        llm_provider=pipeline.settings.llm_provider,
        top_k=k,
        split=split,
        summaries=summaries,
        refusal_calibration=refusal_cal,
        embedder_comparison=emb_rows,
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
