"""Reciprocal Rank Fusion (RRF) for combining dense and sparse retrieval rankings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from hybrid_rag.models import Chunk, RetrievedChunk

if TYPE_CHECKING:
    from hybrid_rag.retrieval.embeddings import Embedder


def reciprocal_rank_fusion(
    dense_results: list[tuple[Chunk, float]],
    sparse_results: list[tuple[Chunk, float]],
    top_k: int = 20,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> list[RetrievedChunk]:
    """Merge dense and sparse rankings using weighted Reciprocal Rank Fusion.

    RRF(d) = w_dense / (k + rank_dense(d)) + w_sparse / (k + rank_sparse(d))
    """
    merged: dict[str, RetrievedChunk] = {}

    for rank, (chunk, score) in enumerate(dense_results, start=1):
        contrib = dense_weight / (rrf_k + rank)
        merged[chunk.chunk_id] = RetrievedChunk(
            chunk=chunk,
            final_score=contrib,
            dense_score=round(score, 6),
            dense_rank=rank,
            rrf_score=round(contrib, 6),
        )

    for rank, (chunk, score) in enumerate(sparse_results, start=1):
        contrib = sparse_weight / (rrf_k + rank)
        if chunk.chunk_id in merged:
            item = merged[chunk.chunk_id]
            new_rrf = (item.rrf_score or 0.0) + contrib
            item.sparse_score = round(score, 6)
            item.sparse_rank = rank
            item.rrf_score = round(new_rrf, 6)
            item.final_score = round(new_rrf, 6)
        else:
            merged[chunk.chunk_id] = RetrievedChunk(
                chunk=chunk,
                final_score=round(contrib, 6),
                sparse_score=round(score, 6),
                sparse_rank=rank,
                rrf_score=round(contrib, 6),
            )

    ranked = sorted(merged.values(), key=lambda x: x.final_score, reverse=True)
    return ranked[:top_k]


def _cosine_norm_rows(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return vecs / norms


def deduplicate_and_mmr(
    candidates: list[RetrievedChunk],
    query_vector: list[float],
    embedder: Embedder,
    top_k: int = 20,
    lambda_mult: float = 0.70,
    dedup_threshold: float = 0.92,
) -> list[RetrievedChunk]:
    """Filter near-duplicate chunks and select diverse candidates via Maximal Marginal Relevance."""
    if len(candidates) <= 1:
        return candidates[:top_k]

    texts = [c.chunk.text for c in candidates]
    raw_vecs = np.asarray(embedder.embed_documents(texts), dtype=np.float32)
    doc_vecs = _cosine_norm_rows(raw_vecs)

    q = np.asarray(query_vector, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm > 0:
        q = q / q_norm

    # Near-duplicate suppression keeping highest fused-score copy
    sim_matrix = doc_vecs @ doc_vecs.T
    kept_indices: list[int] = []
    seen_texts: set[str] = set()
    for idx, cand in enumerate(candidates):
        norm_text = " ".join(cand.chunk.text.lower().split())
        if norm_text in seen_texts:
            continue
        if any(float(sim_matrix[idx, k_idx]) >= dedup_threshold for k_idx in kept_indices):
            continue
        seen_texts.add(norm_text)
        kept_indices.append(idx)

    if len(kept_indices) <= 1 or top_k <= 1:
        return [candidates[i] for i in kept_indices[:top_k]]

    q_sims = doc_vecs @ q
    max_prior = max((candidates[i].final_score for i in kept_indices), default=1.0) or 1.0
    rel_scores = {
        i: 0.5 * (candidates[i].final_score / max_prior) + 0.5 * max(0.0, float(q_sims[i]))
        for i in kept_indices
    }

    selected: list[int] = [kept_indices[0]]
    remaining = kept_indices[1:]

    while remaining and len(selected) < top_k:
        best_idx = remaining[0]
        best_mmr = float("-inf")
        for idx in remaining:
            redundancy = max(float(sim_matrix[idx, s_idx]) for s_idx in selected)
            mmr_score = lambda_mult * rel_scores[idx] - (1.0 - lambda_mult) * redundancy
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [candidates[i] for i in selected]
