"""Unit tests for the 5 retrieval upgrades and multi-strategy ablation workbench."""

from __future__ import annotations

from pathlib import Path

from hybrid_rag.config import PROJECT_ROOT, Settings
from hybrid_rag.evaluation.runner import ALL_STRATEGIES, render_ablation_markdown, run_ablation_suite
from hybrid_rag.generation.llm import LLMGeneration, LLMProvider
from hybrid_rag.models import Chunk, Document, GoldenCase, QueryRequest, RetrievedChunk
from hybrid_rag.retrieval.embeddings import FastHashEmbedder
from hybrid_rag.retrieval.fusion import deduplicate_and_mmr
from hybrid_rag.retrieval.pipeline import HybridRAGPipeline
from hybrid_rag.retrieval.query_rewriter import (
    generate_hypothetical_passage,
    generate_multi_queries,
    infer_metadata_filters,
)


def _offline_settings(**overrides) -> Settings:
    return Settings(
        embedding_backend="tfidf",
        reranker_backend="lexical",
        vector_store_backend="memory",
        cache_enabled=False,
        thresholds_path=str(PROJECT_ROOT / "config" / "eval_thresholds_fast.yaml"),
        **overrides,
    )


def test_parent_doc_expansion_merges_section_siblings():
    settings = _offline_settings(chunk_size=180, chunk_overlap=20, parent_max_chars=1200)
    pipeline = HybridRAGPipeline(settings=settings)
    doc = Document(
        doc_id="parent-test",
        title="Parent Test Runbook",
        source="parent.md",
        content=(
            "# Parent Test Runbook\n\n"
            "## CoreDNS Conntrack Remediation\n"
            "First sibling paragraph discusses Alpine musl UDP parallel A and AAAA race drops cleanly.\n\n"
            "Second sibling paragraph specifies ndots:2 and single-request-reopen remediation token XYZ-991."
        ),
    )
    pipeline.ingest_documents([doc], rebuild=True)
    parent_hits, _ = pipeline.retrieve("Alpine musl UDP parallel race", strategy="hybrid_parent_doc", top_k=2)
    assert len(parent_hits) >= 1
    assert "XYZ-991" in parent_hits[0].chunk.text


def test_metadata_routing_single_vs_multihop_and_pipeline():
    pg_filter = infer_metadata_filters("How to resolve PostgreSQL deadlock SQLSTATE 40P01?")
    assert pg_filter == {"service_scope__contains": "PostgreSQL"}

    redis_filter = infer_metadata_filters("Which Redis eviction policy prevents OOM on queues?")
    assert redis_filter == {"service_scope__contains": "Redis"}

    # Multi-domain queries must NOT collapse to a single domain filter
    multi = infer_metadata_filters("Why does Kubernetes Ingress cause FastAPI Uvicorn keep-alive 502 resets?")
    assert multi is None

    # Generic query stays unfiltered
    assert infer_metadata_filters("What is the escalation process for holidays?") is None

    pipeline = HybridRAGPipeline(settings=_offline_settings())
    pipeline.ingest_documents(
        [
            Document(
                doc_id="pg-doc",
                title="Postgres",
                source="pg.md",
                content="# Postgres\n**Service Scope:** PostgreSQL 16\nUse pg_blocking_pids to triage SQLSTATE 40P01.",
                metadata={"doc_type": "markdown", "service_scope": "PostgreSQL 16"},
            ),
            Document(
                doc_id="rd-doc",
                title="Redis",
                source="rd.md",
                content="# Redis\n**Service Scope:** Redis 7.2\nSQLSTATE 40P01 note unrelated test distraction.",
                metadata={"doc_type": "markdown", "service_scope": "Redis 7.2"},
            ),
        ],
        rebuild=True,
    )
    hits, _ = pipeline.retrieve("PostgreSQL SQLSTATE 40P01", strategy="hybrid_metadata_routed", top_k=2)
    assert hits[0].chunk.doc_id == "pg-doc"


def test_mmr_deduplication_suppresses_near_duplicates():
    embedder = FastHashEmbedder(n_features=256)
    c1 = Chunk(
        chunk_id="a#c0", doc_id="a", title="A", source="a.md", section="S", chunk_index=0,
        text="Exit Code 137 indicates the Linux OOM killer sent SIGKILL for limits.memory.",
    )
    c2_dup = Chunk(
        chunk_id="b#c0", doc_id="b", title="B", source="b.md", section="S", chunk_index=0,
        text="Exit Code 137 indicates the Linux OOM killer sent SIGKILL for limits.memory.",
    )
    c3_diverse = Chunk(
        chunk_id="c#c0", doc_id="c", title="C", source="c.md", section="S", chunk_index=0,
        text="Configure startupProbe failureThreshold 30 and periodSeconds 10 for slow JVMs.",
    )
    cands = [
        RetrievedChunk(chunk=c1, final_score=0.90),
        RetrievedChunk(chunk=c2_dup, final_score=0.89),
        RetrievedChunk(chunk=c3_diverse, final_score=0.70),
    ]
    q_vec = embedder.embed_query("Exit Code 137 OOMKilled startupProbe")
    mmr_out = deduplicate_and_mmr(cands, q_vec, embedder=embedder, top_k=2, lambda_mult=0.6, dedup_threshold=0.92)
    assert [r.chunk.chunk_id for r in mmr_out] == ["a#c0", "c#c0"]


def test_hyde_multiquery_and_pipeline_query():
    class _FakeGenLLM(LLMProvider):
        model_name = "gen-hyde"

        def generate(self, query: str, chunks: list[RetrievedChunk], history=None) -> LLMGeneration:
            return LLMGeneration(
                answer="Inspect kubectl describe pod for OOMKilled Exit Code 137 and raise limits.memory.",
                model_used=self.model_name,
                prompt_tokens=10,
                completion_tokens=15,
            )

    hyde_llm = generate_hypothetical_passage("Why did pod die with 137?", llm=_FakeGenLLM())
    assert "OOMKilled" in hyde_llm

    hyde_offline = generate_hypothetical_passage("PostgreSQL replica WAL cancellation")
    assert "max_standby_streaming_delay" in hyde_offline

    variants = generate_multi_queries("CoreDNS ndots:5 slow DNS lookups on Alpine", max_variants=3)
    assert len(variants) == 3
    assert len(set(variants)) == 3

    pipeline = HybridRAGPipeline(settings=_offline_settings())
    pipeline.ensure_corpus_loaded()

    for strat in ("hybrid_mmr_rerank", "hybrid_hyde_rerank", "hybrid_multiquery_rerank"):
        resp = pipeline.query(QueryRequest(query="Why did CoreDNS add 5s delay on Alpine?", strategy=strat, top_k=3))
        assert resp.strategy == strat
        assert len(resp.retrieved_chunks) > 0


def test_full_9_row_ablation_and_embedder_comparison(tmp_path: Path):
    pipeline = HybridRAGPipeline(settings=_offline_settings(reports_dir=str(tmp_path / "reports")))
    pipeline.ensure_corpus_loaded()
    mini_cases = [
        GoldenCase(
            case_id="m1",
            category="exact_error_code",
            split="held_out",
            query="What causes Exit Code 137 OOMKilled in Kubernetes?",
            expected_doc_ids=["k8s-pod-crashloop"],
            expected_sections=["OOMKilled"],
            expected_keywords=["137", "OOMKilled"],
            reference_answer="Exit Code 137 indicates SIGKILL from OOM killer.",
        ),
        GoldenCase(
            case_id="m2",
            category="out_of_scope",
            split="held_out",
            query="What is the office Wi-Fi password?",
            expected_doc_ids=[],
            expected_keywords=[],
            reference_answer="Not documented in engineering runbooks.",
            unanswerable=True,
        ),
    ]
    report = run_ablation_suite(
        pipeline,
        cases=mini_cases,
        strategies=ALL_STRATEGIES,
        top_k=3,
        save_reports=True,
        compare_embedder_specs=[("tfidf", "hash-512d"), ("tfidf", "hash-baseline")],
    )
    assert len(report.summaries) == 9
    assert {s.strategy for s in report.summaries} == set(ALL_STRATEGIES)
    assert len(report.embedder_comparison) == 2

    md = render_ablation_markdown(report)
    assert "hybrid_parent_doc" in md
    assert "hybrid_metadata_routed" in md
    assert "hybrid_mmr_rerank" in md
    assert "hybrid_hyde_rerank" in md
    assert "hybrid_multiquery_rerank" in md
    assert "Embedder Comparison Ablation" in md
