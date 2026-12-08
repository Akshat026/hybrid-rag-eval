"""Unit tests for semantic cache, evaluation metrics, and regression gate."""

import sqlite3
import time
from pathlib import Path

from hybrid_rag.cache import SemanticCache
from hybrid_rag.evaluation.metrics import (
    compute_context_recall,
    compute_faithfulness,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from hybrid_rag.evaluation.runner import check_regression_gate
from hybrid_rag.models import (
    AblationReport,
    Chunk,
    QueryResponse,
    RetrievedChunk,
    StrategySummary,
)
from hybrid_rag.retrieval.embeddings import FastHashEmbedder


def _make_rc(chunk_id: str, doc_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            title=doc_id,
            source=f"{doc_id}.md",
            section="Main",
            chunk_index=0,
            text=text,
        ),
        final_score=0.9,
    )


def test_ir_and_faithfulness_metrics():
    retrieved = ["doc-b", "doc-a", "doc-c"]
    expected = ["doc-a"]
    assert recall_at_k(retrieved, expected, k=3) == 1.0
    assert mrr_at_k(retrieved, expected, k=3) == 0.5
    assert 0.6 <= ndcg_at_k(retrieved, expected, k=3) <= 0.65

    chunks = [_make_rc("doc-a#c0", "doc-a", "Exit Code 137 means kernel OOM killer sent SIGKILL due to limits.memory.")]
    assert compute_context_recall(chunks, ["137", "sigkill", "limits.memory"]) == 1.0
    assert compute_faithfulness("Exit Code 137 means kernel OOM killer sent SIGKILL [doc-a#c0].", chunks) >= 0.9
    assert compute_faithfulness("Completely unrelated quantum unicorn banana sentence.", chunks) < 0.5


def test_semantic_cache_hit_and_clear(tmp_path: Path):
    embedder = FastHashEmbedder()
    cache = SemanticCache(db_path=tmp_path / "cache.db", similarity_threshold=0.90)
    q_vec = embedder.embed_query("How do I fix Exit Code 137 OOMKilled?")

    assert cache.lookup(q_vec, strategy="hybrid_rrf_rerank", top_k=5) is None

    resp = QueryResponse(
        query="How do I fix Exit Code 137 OOMKilled?",
        strategy="hybrid_rrf_rerank",
        answer="Increase resources.limits.memory [k8s-pod-crashloop#c0].",
    )
    cache.store(resp.query, q_vec, "hybrid_rrf_rerank", 5, resp)

    hit = cache.lookup(q_vec, strategy="hybrid_rrf_rerank", top_k=5)
    assert hit is not None
    cached_resp, sim = hit
    assert sim >= 0.99
    assert cached_resp.answer == resp.answer

    assert cache.clear() == 1
    assert cache.lookup(q_vec, strategy="hybrid_rrf_rerank", top_k=5) is None
    cache.close()


def test_semantic_cache_namespace_ttl_and_max_entries(tmp_path: Path):
    embedder = FastHashEmbedder()
    db_path = tmp_path / "cache_ns.db"
    q_vec = embedder.embed_query("How do I fix PostgreSQL deadlocks?")
    resp = QueryResponse(
        query="How do I fix PostgreSQL deadlocks?",
        strategy="hybrid_rrf_rerank",
        answer="Use deterministic lock ordering [postgres-replication-deadlocks#c0].",
    )

    # Namespace isolation
    cache_a = SemanticCache(db_path=db_path, similarity_threshold=0.90, namespace="llm=mock", max_entries=2)
    cache_b = SemanticCache(db_path=db_path, similarity_threshold=0.90, namespace="llm=gemini", max_entries=2)
    cache_a.store(resp.query, q_vec, "hybrid_rrf_rerank", 5, resp)
    assert cache_a.lookup(q_vec, "hybrid_rrf_rerank", 5) is not None
    assert cache_b.lookup(q_vec, "hybrid_rrf_rerank", 5) is None

    # Max-entries eviction (keep latest 2)
    q2 = embedder.embed_query("Query two about DNS ndots:5")
    q3 = embedder.embed_query("Query three about Exit Code 137")
    cache_a.store("q2", q2, "hybrid_rrf_rerank", 5, resp.model_copy(update={"query": "q2"}))
    cache_a.store("q3", q3, "hybrid_rrf_rerank", 5, resp.model_copy(update={"query": "q3"}))
    assert cache_a.stats()["entries"] == 2
    assert cache_a.lookup(q_vec, "hybrid_rrf_rerank", 5) is None  # oldest entry evicted
    cache_a.close()
    cache_b.close()

    # TTL expiration
    cache_ttl = SemanticCache(db_path=tmp_path / "cache_ttl.db", similarity_threshold=0.90, ttl_seconds=10)
    cache_ttl.store(resp.query, q_vec, "hybrid_rrf_rerank", 5, resp)
    conn = sqlite3.connect(tmp_path / "cache_ttl.db")
    conn.execute("UPDATE semantic_cache SET created_at = ?", (time.time() - 60,))
    conn.commit()
    conn.close()
    assert cache_ttl.lookup(q_vec, "hybrid_rrf_rerank", 5) is None
    assert cache_ttl.stats()["entries"] == 0
    cache_ttl.close()


def test_regression_gate_passes_and_catches_regressions(tmp_path: Path):
    thresholds = tmp_path / "thresholds.yaml"
    thresholds.write_text(
        """
default_strategy: hybrid_rrf_rerank
thresholds:
  min_recall_at_k: 0.85
  min_mrr_at_k: 0.75
  min_faithfulness: 0.75
  max_p95_latency_ms: 2000.0
require_hybrid_beats_dense_mrr: true
""",
        encoding="utf-8",
    )

    good = StrategySummary(
        strategy="hybrid_rrf_rerank",
        num_cases=10,
        recall_at_k=0.95,
        precision_at_k=0.70,
        mrr_at_k=0.88,
        ndcg_at_k=0.90,
        context_precision=0.82,
        context_recall=0.88,
        faithfulness=0.91,
        answer_relevance=0.80,
        p50_latency_ms=45.0,
        p95_latency_ms=95.0,
        avg_cost_usd=0.0,
    )
    dense = good.model_copy(update={"strategy": "dense_only", "mrr_at_k": 0.72})

    passing_report = AblationReport(
        timestamp_utc="2026-12-08T00:00:00Z",
        embedding_backend="tfidf",
        reranker_backend="lexical",
        llm_provider="mock",
        top_k=5,
        summaries=[dense, good],
    )
    res_pass = check_regression_gate(passing_report, thresholds)
    assert res_pass.passed is True

    regressed = good.model_copy(update={"mrr_at_k": 0.65, "faithfulness": 0.60})
    failing_report = passing_report.model_copy(update={"summaries": [dense, regressed]})
    res_fail = check_regression_gate(failing_report, thresholds)
    assert res_fail.passed is False
    assert len(res_fail.failures) >= 2
