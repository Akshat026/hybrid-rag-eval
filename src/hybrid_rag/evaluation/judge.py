"""Optional LLM-as-a-Judge evaluator scoring faithfulness and answer relevance."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from hybrid_rag.evaluation.entailment import LexicalEntailmentScorer, verify_citation_entailment
from hybrid_rag.evaluation.metrics import compute_answer_relevance, compute_faithfulness
from hybrid_rag.models import Chunk, RetrievedChunk

if TYPE_CHECKING:
    from hybrid_rag.generation.llm import LLMProvider
    from hybrid_rag.retrieval.embeddings import Embedder

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

_JUDGE_PROMPT_TEMPLATE = """You are a strict RAG evaluation judge.
Score the assistant answer on two 0.0-to-1.0 scales:
1. "faithfulness": Are all factual claims in the answer directly supported by the retrieved context? (1.0 = completely grounded, 0.0 = hallucinated)
2. "answer_relevance": Does the answer accurately address the user's question compared to the reference answer? (1.0 = complete & accurate, 0.0 = irrelevant/wrong)

Return ONLY valid JSON: {{"faithfulness": <float>, "answer_relevance": <float>, "reason": "<brief reason>"}}

Question: {query}
Reference Answer: {reference_answer}
Assistant Answer: {answer}

Retrieved Context:
{context}
"""


@dataclass
class JudgeScore:
    """Structured LLM-judge output."""

    faithfulness: float
    answer_relevance: float
    reason: str = ""


def _clamp01(value: object, fallback: float) -> float:
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return fallback
    return round(max(0.0, min(1.0, num)), 4)


class LLMJudge:
    """Uses a configured LLMProvider to judge answer faithfulness and relevance."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def score(
        self,
        query: str,
        answer: str,
        reference_answer: str,
        chunks: list[RetrievedChunk],
        fallback_faithfulness: float,
        fallback_relevance: float,
    ) -> JudgeScore:
        context = "\n\n---\n\n".join(
            f"[{rc.chunk.chunk_id}] ({rc.chunk.title} — {rc.chunk.section})\n{rc.chunk.text}"
            for rc in chunks
        )
        prompt = _JUDGE_PROMPT_TEMPLATE.format(
            query=query,
            reference_answer=reference_answer,
            answer=answer,
            context=context,
        )
        try:
            gen = self.llm.generate(prompt, chunks)
            match = _JSON_BLOCK_RE.search(gen.answer)
            if not match:
                return JudgeScore(fallback_faithfulness, fallback_relevance, "judge-no-json-fallback")
            parsed = json.loads(match.group(0))
            return JudgeScore(
                faithfulness=_clamp01(parsed.get("faithfulness"), fallback_faithfulness),
                answer_relevance=_clamp01(parsed.get("answer_relevance"), fallback_relevance),
                reason=str(parsed.get("reason", "")),
            )
        except Exception:
            return JudgeScore(fallback_faithfulness, fallback_relevance, "judge-error-fallback")


class JudgeCalibrationCase(BaseModel):
    """Single human-labeled example for calibrating faithfulness and relevance judges."""

    case_id: str
    query: str
    context_chunk_id: str
    context_text: str
    reference_answer: str
    candidate_answer: str
    human_faithful: bool
    human_relevant: bool
    hallucination_type: str = "grounded"


class JudgeCalibrationCaseResult(BaseModel):
    """Per-case calibration comparison between human labels, judge, and heuristic."""

    case_id: str
    hallucination_type: str
    human_faithful: bool
    judge_faithfulness: float
    judge_pred_faithful: bool
    heuristic_faithfulness: float
    heuristic_pred_faithful: bool
    human_relevant: bool
    judge_relevance: float
    judge_pred_relevant: bool
    used_fallback: bool = False
    reason: str = ""


class JudgeCalibrationReport(BaseModel):
    """Summary agreement, F1, Cohen's kappa, and error breakdown for LLMJudge."""

    dataset_path: str
    num_cases: int
    threshold: float
    judge_backend: str
    fallback_count: int = 0
    faithfulness_agreement: float
    faithfulness_precision: float
    faithfulness_recall: float
    faithfulness_f1: float
    faithfulness_kappa: float
    faithfulness_mae: float
    relevance_agreement: float
    relevance_mae: float
    heuristic_agreement: float
    heuristic_kappa: float
    heuristic_f1: float
    confusion_matrix: dict[str, int]
    by_hallucination_type: dict[str, dict[str, float | int]] = Field(default_factory=dict)
    cases: list[JudgeCalibrationCaseResult] = Field(default_factory=list)


def _confusion_counts(y_true: list[bool], y_pred: list[bool]) -> tuple[int, int, int, int]:
    tp = tn = fp = fn = 0
    for t, p in zip(y_true, y_pred, strict=True):
        if t and p:
            tp += 1
        elif not t and not p:
            tn += 1
        elif not t and p:
            fp += 1
        else:
            fn += 1
    return tp, tn, fp, fn


def cohens_kappa(y_true: list[bool], y_pred: list[bool]) -> float:
    """Compute binary Cohen's kappa measuring inter-rater agreement beyond chance."""
    if not y_true or len(y_true) != len(y_pred):
        return 0.0
    n = len(y_true)
    tp, tn, fp, fn = _confusion_counts(y_true, y_pred)
    po = (tp + tn) / n
    pe = (((tp + fp) * (tp + fn)) + ((fn + tn) * (fp + tn))) / (n * n)
    if 1.0 - pe <= 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def _binary_stats(
    y_true: list[bool], y_pred: list[bool]
) -> tuple[float, float, float, float, float, dict[str, int]]:
    if not y_true:
        return 0.0, 0.0, 0.0, 0.0, 0.0, {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    n = len(y_true)
    tp, tn, fp, fn = _confusion_counts(y_true, y_pred)
    agreement = round((tp + tn) / n, 4)
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    kappa = cohens_kappa(y_true, y_pred)
    return agreement, precision, recall, f1, kappa, {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _chunk_from_calibration_case(case: JudgeCalibrationCase) -> RetrievedChunk:
    doc_id = case.context_chunk_id.split("#", maxsplit=1)[0]
    chunk = Chunk(
        chunk_id=case.context_chunk_id,
        doc_id=doc_id,
        title=doc_id,
        source=doc_id,
        section="calibration",
        chunk_index=0,
        text=case.context_text,
    )
    return RetrievedChunk(chunk=chunk, final_score=1.0)


def calibrate_judge(
    judge_or_llm: LLMJudge | LLMProvider | None,
    calibration_path: str | Path,
    embedder: Embedder | None = None,
    threshold: float = 0.60,
    save_path: str | Path | None = None,
) -> JudgeCalibrationReport:
    """Evaluate LLMJudge against a human-labeled calibration dataset and report agreement."""
    path = Path(calibration_path)
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    cases = [JudgeCalibrationCase(**item) for item in raw_items]

    if isinstance(judge_or_llm, LLMJudge):
        judge: LLMJudge | None = judge_or_llm
        backend_name = type(judge_or_llm.llm).__name__
    elif judge_or_llm is not None:
        judge = LLMJudge(judge_or_llm)
        backend_name = type(judge_or_llm).__name__
    else:
        judge = None
        backend_name = "entailment-heuristic-offline"

    entailment_scorer = LexicalEntailmentScorer()
    case_results: list[JudgeCalibrationCaseResult] = []
    fallback_count = 0

    for case in cases:
        rc = _chunk_from_calibration_case(case)
        heuristic_f = compute_faithfulness(case.candidate_answer, [rc], embedder=embedder)
        heuristic_r = compute_answer_relevance(
            case.query, case.candidate_answer, case.reference_answer, embedder=embedder
        )
        _, _, entail_rate, _ = verify_citation_entailment(
            case.candidate_answer, [rc], scorer=entailment_scorer
        )
        fallback_f = round(min(heuristic_f, entail_rate), 4) if entail_rate is not None else heuristic_f

        used_fallback = judge is None
        if judge is not None:
            scored = judge.score(
                query=case.query,
                answer=case.candidate_answer,
                reference_answer=case.reference_answer,
                chunks=[rc],
                fallback_faithfulness=fallback_f,
                fallback_relevance=heuristic_r,
            )
            used_fallback = scored.reason in ("judge-no-json-fallback", "judge-error-fallback")
            if used_fallback:
                fallback_count += 1
            judge_f = scored.faithfulness
            judge_r = scored.answer_relevance
            reason = scored.reason
        else:
            fallback_count += 1
            judge_f = fallback_f
            judge_r = heuristic_r
            reason = "offline-entailment-fallback"

        case_results.append(
            JudgeCalibrationCaseResult(
                case_id=case.case_id,
                hallucination_type=case.hallucination_type,
                human_faithful=case.human_faithful,
                judge_faithfulness=judge_f,
                judge_pred_faithful=judge_f >= threshold,
                heuristic_faithfulness=heuristic_f,
                heuristic_pred_faithful=heuristic_f >= threshold,
                human_relevant=case.human_relevant,
                judge_relevance=judge_r,
                judge_pred_relevant=judge_r >= threshold,
                used_fallback=used_fallback,
                reason=reason,
            )
        )

    y_true_f = [c.human_faithful for c in case_results]
    y_pred_f = [c.judge_pred_faithful for c in case_results]
    h_pred_f = [c.heuristic_pred_faithful for c in case_results]

    agree, prec, rec, f1, kappa, cm = _binary_stats(y_true_f, y_pred_f)
    h_agree, _, _, h_f1, h_kappa, _ = _binary_stats(y_true_f, h_pred_f)

    f_mae = round(
        sum(abs((1.0 if c.human_faithful else 0.0) - c.judge_faithfulness) for c in case_results)
        / max(len(case_results), 1),
        4,
    )

    y_true_r = [c.human_relevant for c in case_results]
    y_pred_r = [c.judge_pred_relevant for c in case_results]
    rel_agree = round(
        sum(1 for t, p in zip(y_true_r, y_pred_r, strict=True) if t == p) / max(len(case_results), 1), 4
    )
    rel_mae = round(
        sum(abs((1.0 if c.human_relevant else 0.0) - c.judge_relevance) for c in case_results)
        / max(len(case_results), 1),
        4,
    )

    grouped: dict[str, list[JudgeCalibrationCaseResult]] = defaultdict(list)
    for c in case_results:
        grouped[c.hallucination_type].append(c)

    by_type: dict[str, dict[str, float | int]] = {}
    for h_type, items in sorted(grouped.items()):
        n_items = len(items)
        j_acc = round(sum(1 for x in items if x.judge_pred_faithful == x.human_faithful) / n_items, 4)
        h_acc = round(sum(1 for x in items if x.heuristic_pred_faithful == x.human_faithful) / n_items, 4)
        by_type[h_type] = {
            "count": n_items,
            "judge_accuracy": j_acc,
            "heuristic_accuracy": h_acc,
        }

    report = JudgeCalibrationReport(
        dataset_path=str(path),
        num_cases=len(case_results),
        threshold=threshold,
        judge_backend=backend_name,
        fallback_count=fallback_count,
        faithfulness_agreement=agree,
        faithfulness_precision=prec,
        faithfulness_recall=rec,
        faithfulness_f1=f1,
        faithfulness_kappa=kappa,
        faithfulness_mae=f_mae,
        relevance_agreement=rel_agree,
        relevance_mae=rel_mae,
        heuristic_agreement=h_agree,
        heuristic_kappa=h_kappa,
        heuristic_f1=h_f1,
        confusion_matrix=cm,
        by_hallucination_type=by_type,
        cases=case_results,
    )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return report


def render_calibration_markdown(report: JudgeCalibrationReport) -> str:
    """Format JudgeCalibrationReport as a concise Markdown summary table."""
    cm = report.confusion_matrix
    lines = [
        f"## LLM Judge Calibration ({report.num_cases} Human-Labeled Cases)",
        "",
        f"- **Judge Backend**: `{report.judge_backend}` (fallbacks: `{report.fallback_count}/{report.num_cases}`, threshold: `{report.threshold:.2f}`)",
        f"- **Judge Faithfulness**: agreement `{report.faithfulness_agreement:.3f}` | F1 `{report.faithfulness_f1:.3f}` | Cohen's κ `{report.faithfulness_kappa:.3f}` | MAE `{report.faithfulness_mae:.3f}`",
        f"- **Heuristic Baseline**: agreement `{report.heuristic_agreement:.3f}` | F1 `{report.heuristic_f1:.3f}` | Cohen's κ `{report.heuristic_kappa:.3f}`",
        f"- **Answer Relevance**: agreement `{report.relevance_agreement:.3f}` | MAE `{report.relevance_mae:.3f}`",
        f"- **Confusion Matrix**: TP={cm['tp']}, FP={cm['fp']}, FN={cm['fn']}, TN={cm['tn']}",
        "",
        "| Failure / Grounding Slice | Cases | Judge Accuracy | Heuristic Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for h_type, stats in report.by_hallucination_type.items():
        lines.append(
            f"| `{h_type}` | {int(stats['count'])} | {stats['judge_accuracy']:.3f} | {stats['heuristic_accuracy']:.3f} |"
        )
    return "\n".join(lines)
