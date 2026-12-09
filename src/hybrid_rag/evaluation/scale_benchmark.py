"""Realistic-scale (5k-50k+ chunks) latency, throughput, memory, and retrieval quality benchmark."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import gc
import os
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from hybrid_rag.config import Settings
from hybrid_rag.evaluation.metrics import mrr_at_k, recall_at_k
from hybrid_rag.evaluation.runner import ALL_STRATEGIES, load_golden_dataset
from hybrid_rag.ingestion.chunker import chunk_documents
from hybrid_rag.ingestion.public_corpus import load_or_build_scale_corpus
from hybrid_rag.models import RetrievalStrategy
from hybrid_rag.retrieval.pipeline import HybridRAGPipeline


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB without external dependencies."""
    if sys.platform == "win32":
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.c_void_p, ctypes.wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            handle = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024 * 1024), 2)
        except Exception:
            return 0.0
    statm = Path("/proc/self/statm")
    sysconf = getattr(os, "sysconf", None)
    if statm.exists() and callable(sysconf):
        try:
            pages = int(statm.read_text(encoding="utf-8").split()[1])
            return round((pages * int(sysconf("SC_PAGE_SIZE"))) / (1024 * 1024), 2)
        except Exception:
            pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # type: ignore[attr-defined]
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return round(usage / divisor, 2)
    except Exception:
        return 0.0


class ScaleIngestMetrics(BaseModel):
    """Ingestion timing breakdown for one corpus scale tier."""

    chunking_s: float
    embedding_s: float
    indexing_s: float
    total_ingest_s: float
    chunks_per_sec: float


class ScaleMemoryMetrics(BaseModel):
    """Memory footprint before ingest, after ingest, and post-query warmup."""

    rss_before_mb: float
    rss_after_ingest_mb: float
    rss_delta_mb: float
    rss_after_queries_mb: float
    estimated_vector_mb: float


class ScaleStrategyResult(BaseModel):
    """Latency percentiles and retrieval quality for one strategy at a given chunk scale."""

    strategy: RetrievalStrategy
    num_queries: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    qps: float
    recall_at_k: float
    mrr_at_k: float


class ScaleTierResult(BaseModel):
    """Complete ingestion, memory, and retrieval benchmark results for one chunk tier."""

    target_chunks: int
    actual_chunks: int
    num_docs: int
    embedding_backend: str
    embedding_model: str
    embedding_dim: int
    reranker_backend: str
    reranker_model: str
    vector_store_backend: str
    sparse_backend: str
    ingest: ScaleIngestMetrics
    memory: ScaleMemoryMetrics
    strategies: list[ScaleStrategyResult] = Field(default_factory=list)


class ScaleBenchmarkReport(BaseModel):
    """Multi-tier scale benchmark report across 5k-50k+ chunks."""

    timestamp_utc: str
    platform: str
    top_k: int
    corpus_source: str
    tiers: list[ScaleTierResult] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def benchmark_scale_tier(
    target_chunks: int,
    base_settings: Settings,
    public_corpus_dir: str | Path | None = None,
    strategies: Sequence[RetrievalStrategy] = ALL_STRATEGIES,
    num_queries: int = 30,
    top_k: int = 5,
    embed_batch_size: int = 256,
) -> ScaleTierResult:
    """Build a target_chunks-sized corpus, ingest with timings + RSS tracking, and measure query p50/p95/p99."""
    gc.collect()
    rss_before = get_process_rss_mb()

    tier_settings = base_settings.model_copy(
        update={
            "qdrant_path": ":memory:",
            "fts5_db_path": ":memory:",
            "cache_db_path": ":memory:",
            "cache_enabled": False,
        }
    )
    docs = load_or_build_scale_corpus(
        seed_dir=tier_settings.corpus_dir,
        target_chunks=target_chunks,
        public_dir=public_corpus_dir,
        chunk_size=tier_settings.chunk_size,
        chunk_overlap=tier_settings.chunk_overlap,
    )

    pipeline = HybridRAGPipeline(settings=tier_settings)
    emb_dim = pipeline.embedder.dimension

    t0 = time.perf_counter()
    chunks = chunk_documents(
        docs,
        chunk_size=tier_settings.chunk_size,
        chunk_overlap=tier_settings.chunk_overlap,
        chunk_unit=tier_settings.chunk_unit,
    )
    chunking_s = time.perf_counter() - t0

    texts = [
        f"{c.title} | {c.section}\n{c.text}" if tier_settings.contextual_embeddings else c.text
        for c in chunks
    ]

    t1 = time.perf_counter()
    all_vecs: list[list[float]] = []
    for start in range(0, len(texts), embed_batch_size):
        batch = texts[start : start + embed_batch_size]
        all_vecs.extend(pipeline.embedder.embed_documents(batch))
    embedding_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    pipeline.vector_store.upsert(chunks, all_vecs)
    pipeline.bm25.index_chunks(chunks)
    indexing_s = time.perf_counter() - t2

    # Release transient raw text/vector list buffers before taking steady-state RSS
    del texts, all_vecs
    gc.collect()

    total_ingest_s = chunking_s + embedding_s + indexing_s
    actual_chunks = len(chunks)
    chunks_per_sec = round(actual_chunks / max(total_ingest_s, 1e-6), 2)
    rss_after_ingest = get_process_rss_mb()
    est_vec_mb = round((actual_chunks * emb_dim * 4) / (1024 * 1024), 2)

    all_cases = [c for c in load_golden_dataset(tier_settings.golden_dataset_path) if not c.unanswerable]
    held_out = [c for c in all_cases if c.split == "held_out"]
    query_cases = (held_out or all_cases)[:num_queries]

    strategy_results: list[ScaleStrategyResult] = []
    for strat in strategies:
        if query_cases:
            # Warmup ensures lazy matrices and model kernels are resident before timing
            pipeline.retrieve(query_cases[0].query, strategy=strat, top_k=top_k)

        latencies_ms: list[float] = []
        recalls: list[float] = []
        mrrs: list[float] = []
        for case in query_cases:
            qt0 = time.perf_counter()
            retrieved, _ = pipeline.retrieve(case.query, strategy=strat, top_k=top_k)
            elapsed_ms = (time.perf_counter() - qt0) * 1000
            latencies_ms.append(elapsed_ms)
            doc_ids = [rc.chunk.doc_id for rc in retrieved]
            recalls.append(recall_at_k(doc_ids, case.expected_doc_ids, k=top_k))
            mrrs.append(mrr_at_k(doc_ids, case.expected_doc_ids, k=top_k))

        arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        strategy_results.append(
            ScaleStrategyResult(
                strategy=strat,
                num_queries=len(query_cases),
                p50_ms=round(float(np.percentile(arr, 50)), 2),
                p95_ms=round(float(np.percentile(arr, 95)), 2),
                p99_ms=round(float(np.percentile(arr, 99)), 2),
                mean_ms=round(mean_ms, 2),
                qps=round(1000.0 / max(mean_ms, 1e-6), 2),
                recall_at_k=round(sum(recalls) / max(len(recalls), 1), 4),
                mrr_at_k=round(sum(mrrs) / max(len(mrrs), 1), 4),
            )
        )

    rss_after_queries = get_process_rss_mb()

    return ScaleTierResult(
        target_chunks=target_chunks,
        actual_chunks=actual_chunks,
        num_docs=len(docs),
        embedding_backend=tier_settings.embedding_backend,
        embedding_model=tier_settings.embedding_model,
        embedding_dim=emb_dim,
        reranker_backend=tier_settings.reranker_backend,
        reranker_model=tier_settings.reranker_model,
        vector_store_backend=tier_settings.vector_store_backend,
        sparse_backend=tier_settings.sparse_backend,
        ingest=ScaleIngestMetrics(
            chunking_s=round(chunking_s, 3),
            embedding_s=round(embedding_s, 3),
            indexing_s=round(indexing_s, 3),
            total_ingest_s=round(total_ingest_s, 3),
            chunks_per_sec=chunks_per_sec,
        ),
        memory=ScaleMemoryMetrics(
            rss_before_mb=rss_before,
            rss_after_ingest_mb=rss_after_ingest,
            rss_delta_mb=round(max(0.0, rss_after_ingest - rss_before), 2),
            rss_after_queries_mb=rss_after_queries,
            estimated_vector_mb=est_vec_mb,
        ),
        strategies=strategy_results,
    )


def render_scale_benchmark_markdown(report: ScaleBenchmarkReport) -> str:
    """Format multi-tier scale latency, memory, and retrieval quality as Markdown."""
    lines = [
        "# HybridRAG-Eval Scale Benchmark (5k–50k+ Chunks)",
        "",
        f"- **Timestamp (UTC):** {report.timestamp_utc}",
        f"- **Platform:** `{report.platform}` | **top_k:** `{report.top_k}` | **Corpus:** `{report.corpus_source}`",
        "",
        "## Ingestion Throughput & Memory Scaling",
        "",
        "| Target Chunks | Actual Chunks | Docs | Embedder (`dim`) | Reranker | Vector Store | Ingest (s) | Throughput (chunks/s) | RSS Delta (MB) | Est. Vectors (MB) |",
        "| ---: | ---: | ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for tier in report.tiers:
        emb_label = f"`{tier.embedding_backend}` ({tier.embedding_dim}d)"
        lines.append(
            f"| {tier.target_chunks:,} | {tier.actual_chunks:,} | {tier.num_docs:,} | "
            f"{emb_label} | `{tier.reranker_backend}` | `{tier.vector_store_backend}` | "
            f"{tier.ingest.total_ingest_s:.2f} | {tier.ingest.chunks_per_sec:,.1f} | "
            f"{tier.memory.rss_delta_mb:.1f} | {tier.memory.estimated_vector_mb:.1f} |"
        )

    lines.extend([
        "",
        "## Query Latency (`p50`/`p95`/`p99`) & Quality Under Scale",
        "",
        "| Chunks | Embedder + Reranker | Strategy | Queries | p50 (ms) | p95 (ms) | p99 (ms) | QPS | Recall@k | MRR@k |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tier in report.tiers:
        stack = f"`{tier.embedding_backend}` + `{tier.reranker_backend}`"
        for s in tier.strategies:
            lines.append(
                f"| {tier.actual_chunks:,} | {stack} | `{s.strategy}` | {s.num_queries} | "
                f"{s.p50_ms:.2f} | {s.p95_ms:.2f} | {s.p99_ms:.2f} | {s.qps:.1f} | "
                f"{s.recall_at_k:.3f} | {s.mrr_at_k:.3f} |"
            )

    if report.notes:
        lines.extend(["", "## Notes"])
        for note in report.notes:
            lines.append(f"- {note}")

    return "\n".join(lines) + "\n"


def run_scale_benchmark(
    tiers: Sequence[int] = (5000, 20000, 50000),
    base_settings: Settings | None = None,
    public_corpus_dir: str | Path | None = None,
    strategies: Sequence[RetrievalStrategy] = ALL_STRATEGIES,
    num_queries: int = 30,
    top_k: int = 5,
    save_dir: str | Path | None = None,
    notes: list[str] | None = None,
) -> ScaleBenchmarkReport:
    """Run benchmark_scale_tier across all requested chunk tiers and persist JSON/Markdown reports."""
    cfg = base_settings or Settings()
    tier_results = [
        benchmark_scale_tier(
            target_chunks=t,
            base_settings=cfg,
            public_corpus_dir=public_corpus_dir,
            strategies=strategies,
            num_queries=num_queries,
            top_k=top_k,
        )
        for t in tiers
    ]
    pub_label = f"+ public docs ({public_corpus_dir})" if public_corpus_dir and Path(public_corpus_dir).exists() else ""
    report = ScaleBenchmarkReport(
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        platform=sys.platform,
        top_k=top_k,
        corpus_source=f"{cfg.corpus_dir} {pub_label}".strip(),
        tiers=tier_results,
        notes=notes or [],
    )
    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "scale_benchmark.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        (out_dir / "scale_benchmark.md").write_text(render_scale_benchmark_markdown(report), encoding="utf-8")
    return report
