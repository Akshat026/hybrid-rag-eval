"""Cross-encoder and deterministic lexical rerankers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from itertools import pairwise

from hybrid_rag.models import RetrievedChunk
from hybrid_rag.retrieval.sparse import tokenize_technical


class Reranker(ABC):
    """Second-stage reranker refining fused candidates."""

    @abstractmethod
    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Score and re-order candidates, returning the top_k items."""


class CrossEncoderReranker(Reranker):
    """Cross-encoder neural reranker via SentenceTransformers."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._get_model()
        pairs = [(query, f"{c.chunk.title} | {c.chunk.section}\n{c.chunk.text}") for c in candidates]
        scores = model.predict(pairs, show_progress_bar=False)
        rescored: list[RetrievedChunk] = []
        for item, score in zip(candidates, scores, strict=True):
            copy = item.model_copy()
            copy.rerank_score = round(float(score), 6)
            copy.final_score = round(float(score), 6)
            rescored.append(copy)
        rescored.sort(key=lambda x: x.final_score, reverse=True)
        return rescored[:top_k]


class LexicalOverlapReranker(Reranker):
    """Fast deterministic reranker combining RRF score with exact bigram/token coverage."""

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not candidates:
            return []
        q_tokens = tokenize_technical(query)
        q_set = set(q_tokens)
        q_bigrams = set(pairwise(q_tokens))

        rescored: list[RetrievedChunk] = []
        for item in candidates:
            d_tokens = tokenize_technical(f"{item.chunk.title} {item.chunk.section} {item.chunk.text}")
            d_set = set(d_tokens)
            d_bigrams = set(pairwise(d_tokens))

            uni_cov = len(q_set & d_set) / max(len(q_set), 1)
            bi_cov = len(q_bigrams & d_bigrams) / max(len(q_bigrams), 1)
            base_rrf = item.rrf_score if item.rrf_score is not None else item.final_score
            # Normalize RRF (~0.01..0.04) and combine with exact lexical precision
            score = (base_rrf * 15.0) + (0.65 * uni_cov) + (0.35 * bi_cov)

            copy = item.model_copy()
            copy.rerank_score = round(float(score), 6)
            copy.final_score = round(float(score), 6)
            rescored.append(copy)

        rescored.sort(key=lambda x: x.final_score, reverse=True)
        return rescored[:top_k]


class NoOpReranker(Reranker):
    """Pass-through reranker returning top_k candidates unchanged."""

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        return candidates[:top_k]


def build_reranker(backend: str, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> Reranker:
    """Factory returning the configured Reranker backend."""
    if backend == "cross-encoder":
        return CrossEncoderReranker(model_name=model_name)
    if backend == "lexical":
        return LexicalOverlapReranker()
    if backend == "none":
        return NoOpReranker()
    raise ValueError(f"Unsupported reranker backend: {backend}")
