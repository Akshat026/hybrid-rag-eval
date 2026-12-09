"""Citation entailment verification using deterministic numeric/lexical checks or an NLI Cross-Encoder."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from hybrid_rag.models import RetrievedChunk
from hybrid_rag.retrieval.sparse import tokenize_technical

_CITATION_RE = re.compile(r"\[([a-zA-Z0-9_-]+#c\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_DIGIT_TOKEN_RE = re.compile(r"\b[a-zA-Z]*\d+[a-zA-Z0-9.:_-]*\b")


@dataclass
class CitationEntailmentResult:
    """Entailment check for a single (sentence, cited_chunk_id) pair."""

    chunk_id: str
    sentence: str
    score: float
    entailed: bool
    method: str


class EntailmentScorer(ABC):
    """Abstract scorer returning [0.0, 1.0] entailment confidence for (premise, hypothesis)."""

    method: str = "base"

    @abstractmethod
    def score(self, premise: str, hypothesis: str) -> float:
        """Return entailment confidence in [0.0, 1.0]."""


class LexicalEntailmentScorer(EntailmentScorer):
    """Deterministic entailment check combining technical token recall with strict numeric/code verification."""

    method = "lexical_entailment"

    def score(self, premise: str, hypothesis: str) -> float:
        hyp_tokens = tokenize_technical(hypothesis)
        if not hyp_tokens:
            return 0.0
        prem_set = set(tokenize_technical(premise))
        hyp_set = set(hyp_tokens)

        # Verify numeric/code tokens in the claim appear in the cited chunk
        hyp_codes = {t.lower().rstrip(".") for t in _DIGIT_TOKEN_RE.findall(hypothesis)}
        if hyp_codes:
            prem_low = premise.lower()
            missing_codes = [c for c in hyp_codes if c not in prem_set and c not in prem_low]
            if missing_codes:
                return 0.1

        overlap = len(hyp_set & prem_set) / max(len(hyp_set), 1)
        return round(min(1.0, overlap), 4)


class NLIEntailmentScorer(EntailmentScorer):
    """Neural NLI Cross-Encoder entailment scorer (e.g. cross-encoder/nli-deberta-v3-small)."""

    method = "nli_cross_encoder"

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, premise: str, hypothesis: str) -> float:
        model = self._get_model()
        raw = model.predict([(premise, hypothesis)], show_progress_bar=False)[0]
        if hasattr(raw, "__len__") and len(raw) >= 3:
            # Standard NLI order: [contradiction, entailment, neutral]
            logits = [float(raw[0]), float(raw[1]), float(raw[2])]
            max_l = max(logits)
            exps = [math.exp(x - max_l) for x in logits]
            return round(exps[1] / sum(exps), 4)
        val = float(raw)
        if val < 0.0 or val > 1.0:
            val = 1.0 / (1.0 + math.exp(-val))
        return round(val, 4)


def build_entailment_scorer(
    backend: str = "lexical",
    model_name: str = "cross-encoder/nli-deberta-v3-small",
) -> EntailmentScorer:
    """Factory returning the configured EntailmentScorer."""
    if backend == "nli":
        return NLIEntailmentScorer(model_name=model_name)
    return LexicalEntailmentScorer()


def verify_citation_entailment(
    answer: str,
    chunks: list[RetrievedChunk],
    scorer: EntailmentScorer | None = None,
    threshold: float = 0.45,
) -> tuple[list[str], list[str], float | None, list[CitationEntailmentResult]]:
    """Verify whether cited chunks actually entail the sentences citing them."""
    active_scorer = scorer or LexicalEntailmentScorer()
    chunk_map = {rc.chunk.chunk_id: rc.chunk for rc in chunks}
    results: list[CitationEntailmentResult] = []
    entailed_ids: set[str] = set()
    unentailed_ids: set[str] = set()

    for raw_sent in _SENTENCE_SPLIT_RE.split(answer):
        sent = raw_sent.strip()
        if not sent:
            continue
        cited = [cid for cid in _CITATION_RE.findall(sent) if cid in chunk_map]
        if not cited:
            continue
        hypothesis = _CITATION_RE.sub("", sent).strip()
        if len(hypothesis) < 8:
            continue

        for cid in cited:
            chunk = chunk_map[cid]
            premise = f"{chunk.title} {chunk.section} {chunk.text}"
            sc = active_scorer.score(premise, hypothesis)
            ok = sc >= threshold
            results.append(
                CitationEntailmentResult(
                    chunk_id=cid,
                    sentence=hypothesis,
                    score=sc,
                    entailed=ok,
                    method=active_scorer.method,
                )
            )
            if ok:
                entailed_ids.add(cid)
            else:
                unentailed_ids.add(cid)

    if not results:
        return [], [], None, []

    rate = round(sum(1 for r in results if r.entailed) / len(results), 4)
    return sorted(entailed_ids - unentailed_ids), sorted(unentailed_ids), rate, results
