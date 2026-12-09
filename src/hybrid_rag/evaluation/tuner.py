"""Grid-search hyperparameter tuner for chunk size, RRF k, and dense/sparse weights."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from pydantic import BaseModel

from hybrid_rag.config import Settings
from hybrid_rag.evaluation.runner import evaluate_strategy, load_golden_dataset
from hybrid_rag.ingestion import load_corpus_directory
from hybrid_rag.models import RetrievalStrategy
from hybrid_rag.retrieval.pipeline import HybridRAGPipeline


class TuningTrial(BaseModel):
    """Result for a single hyperparameter combination."""

    chunk_size: int
    chunk_overlap: int
    rrf_k: int
    dense_weight: float
    sparse_weight: float
    recall_at_k: float
    mrr_at_k: float
    context_recall: float
    faithfulness: float
    p95_latency_ms: float
    composite_score: float


def sweep_hyperparameters(
    base_settings: Settings | None = None,
    chunk_sizes: tuple[int, ...] = (350, 450),
    rrf_ks: tuple[int, ...] = (20, 60),
    weight_pairs: tuple[tuple[float, float], ...] = ((1.0, 1.0), (1.0, 1.5), (1.5, 1.0)),
    strategy: RetrievalStrategy = "hybrid_rrf_rerank",
    top_k: int = 5,
    max_cases: int | None = None,
    save_path: str | Path | None = None,
) -> list[TuningTrial]:
    """Run an in-memory parameter sweep and return trials sorted by composite_score descending."""
    cfg = base_settings or Settings(
        embedding_backend="tfidf",
        reranker_backend="lexical",
        vector_store_backend="memory",
        llm_provider="mock",
        cache_enabled=False,
    )
    docs = load_corpus_directory(cfg.corpus_dir)
    cases = [c for c in load_golden_dataset(cfg.golden_dataset_path) if not c.unanswerable]
    if max_cases is not None:
        cases = cases[:max_cases]

    trials: list[TuningTrial] = []
    # Re-use chunks/index across rrf_k & weight pairs for the same chunk_size
    for c_size in chunk_sizes:
        c_overlap = min(cfg.chunk_overlap, max(20, c_size // 5))
        trial_cfg = cfg.model_copy(
            update={
                "chunk_size": c_size,
                "chunk_overlap": c_overlap,
                "vector_store_backend": "memory",
                "qdrant_path": ":memory:",
                "fts5_db_path": ":memory:",
                "cache_enabled": False,
            }
        )
        pipeline = HybridRAGPipeline(settings=trial_cfg)
        pipeline.ingest_documents(docs, rebuild=True)

        for rrf_k, (d_w, s_w) in itertools.product(rrf_ks, weight_pairs):
            pipeline.settings.rrf_k = rrf_k
            pipeline.settings.dense_weight = d_w
            pipeline.settings.sparse_weight = s_w

            summary = evaluate_strategy(pipeline, cases, strategy=strategy, top_k=top_k)
            composite = round(
                0.35 * summary.recall_at_k
                + 0.35 * summary.mrr_at_k
                + 0.20 * summary.context_recall
                + 0.10 * summary.faithfulness,
                4,
            )
            trials.append(
                TuningTrial(
                    chunk_size=c_size,
                    chunk_overlap=c_overlap,
                    rrf_k=rrf_k,
                    dense_weight=d_w,
                    sparse_weight=s_w,
                    recall_at_k=summary.recall_at_k,
                    mrr_at_k=summary.mrr_at_k,
                    context_recall=summary.context_recall,
                    faithfulness=summary.faithfulness,
                    p95_latency_ms=summary.p95_latency_ms,
                    composite_score=composite,
                )
            )

    trials.sort(key=lambda t: (t.composite_score, t.mrr_at_k, -t.p95_latency_ms), reverse=True)
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps([t.model_dump() for t in trials], indent=2),
            encoding="utf-8",
        )
    return trials
