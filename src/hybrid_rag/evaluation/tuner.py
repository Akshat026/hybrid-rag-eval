"""Split-safe grid-search hyperparameter tuner (tunes on 'tune' split, verifies on 'held_out')."""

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
    """Result for a single hyperparameter combination with tune vs held-out generalization metrics."""

    chunk_size: int
    chunk_overlap: int
    rrf_k: int
    dense_weight: float
    sparse_weight: float
    tune_cases: int = 0
    held_out_cases: int = 0
    recall_at_k: float
    mrr_at_k: float
    context_recall: float
    faithfulness: float
    p95_latency_ms: float
    composite_score: float
    held_out_recall_at_k: float | None = None
    held_out_mrr_at_k: float | None = None
    held_out_context_recall: float | None = None
    held_out_composite_score: float | None = None


def _composite(recall: float, mrr: float, ctx_rec: float, faith: float) -> float:
    return round(0.35 * recall + 0.35 * mrr + 0.20 * ctx_rec + 0.10 * faith, 4)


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
    """Sweep on the 'tune' split, evaluate on 'held_out', and rank by 'tune' composite_score."""
    cfg = base_settings or Settings(
        embedding_backend="tfidf",
        reranker_backend="lexical",
        vector_store_backend="memory",
        llm_provider="mock",
        cache_enabled=False,
    )
    docs = load_corpus_directory(cfg.corpus_dir)
    all_answerable = [c for c in load_golden_dataset(cfg.golden_dataset_path) if not c.unanswerable]

    tune_cases = [c for c in all_answerable if c.split == "tune"] or all_answerable
    held_out_cases = [c for c in all_answerable if c.split == "held_out"]
    if max_cases is not None:
        tune_cases = tune_cases[:max_cases]
        held_out_cases = held_out_cases[:max_cases]

    trials: list[TuningTrial] = []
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

            tune_sum = evaluate_strategy(pipeline, tune_cases, strategy=strategy, top_k=top_k)
            tune_comp = _composite(
                tune_sum.recall_at_k,
                tune_sum.mrr_at_k,
                tune_sum.context_recall,
                tune_sum.faithfulness,
            )

            ho_rec = ho_mrr = ho_ctx = ho_comp = None
            if held_out_cases:
                ho_sum = evaluate_strategy(pipeline, held_out_cases, strategy=strategy, top_k=top_k)
                ho_rec = ho_sum.recall_at_k
                ho_mrr = ho_sum.mrr_at_k
                ho_ctx = ho_sum.context_recall
                ho_comp = _composite(ho_rec, ho_mrr, ho_ctx, ho_sum.faithfulness)

            trials.append(
                TuningTrial(
                    chunk_size=c_size,
                    chunk_overlap=c_overlap,
                    rrf_k=rrf_k,
                    dense_weight=d_w,
                    sparse_weight=s_w,
                    tune_cases=len(tune_cases),
                    held_out_cases=len(held_out_cases),
                    recall_at_k=tune_sum.recall_at_k,
                    mrr_at_k=tune_sum.mrr_at_k,
                    context_recall=tune_sum.context_recall,
                    faithfulness=tune_sum.faithfulness,
                    p95_latency_ms=tune_sum.p95_latency_ms,
                    composite_score=tune_comp,
                    held_out_recall_at_k=ho_rec,
                    held_out_mrr_at_k=ho_mrr,
                    held_out_context_recall=ho_ctx,
                    held_out_composite_score=ho_comp,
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
