"""Optional LLM-as-a-Judge evaluator scoring faithfulness and answer relevance."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from hybrid_rag.models import RetrievedChunk

if TYPE_CHECKING:
    from hybrid_rag.generation.llm import LLMProvider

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
