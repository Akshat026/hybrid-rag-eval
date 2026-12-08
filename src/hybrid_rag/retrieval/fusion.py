"""Reciprocal Rank Fusion (RRF) for combining dense and sparse retrieval rankings."""

from __future__ import annotations

from hybrid_rag.models import Chunk, RetrievedChunk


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
