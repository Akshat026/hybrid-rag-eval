"""Unit tests for ingestion, technical BM25 tokenization, RRF fusion, and reranking."""

from pathlib import Path

from hybrid_rag.config import PROJECT_ROOT, Settings
from hybrid_rag.generation.llm import LLMGeneration, LLMProvider
from hybrid_rag.ingestion import chunk_document, load_corpus_directory
from hybrid_rag.models import ChatTurn, Chunk, Document, QueryRequest, RetrievedChunk
from hybrid_rag.retrieval import (
    BM25Retriever,
    HybridRAGPipeline,
    LexicalOverlapReranker,
    SQLiteFTS5Retriever,
    reciprocal_rank_fusion,
    tokenize_technical,
)
from hybrid_rag.retrieval.query_rewriter import condense_follow_up_query, expand_technical_query
from hybrid_rag.retrieval.vector_store import QdrantVectorStore


def test_technical_tokenizer_preserves_error_codes():
    tokens = tokenize_technical("PostgreSQL deadlock SQLSTATE 40P01 and CoreDNS ndots:5 with exit-137")
    assert "40p01" in tokens
    assert "ndots:5" in tokens
    assert "ndots" in tokens
    assert "exit-137" in tokens
    assert "137" in tokens


def test_section_aware_chunking_preserves_headers():
    doc = Document(
        doc_id="sample-doc",
        title="Sample Runbook",
        source="sample.md",
        content="# Sample Runbook\n\n## Section Alpha\n" + ("alpha details. " * 25) + "\n\n## Section Beta\nBeta steps.",
    )
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 2
    sections = {c.section for c in chunks}
    assert "Section Alpha" in sections
    assert "Section Beta" in sections
    assert all(c.doc_id == "sample-doc" for c in chunks)


def test_bundled_corpus_loads_and_bm25_matches_exact_code():
    docs = load_corpus_directory(PROJECT_ROOT / "data" / "corpus")
    assert len(docs) >= 8
    chunks = []
    for d in docs:
        chunks.extend(chunk_document(d, chunk_size=450, chunk_overlap=80))

    bm25 = BM25Retriever()
    bm25.index_chunks(chunks)
    hits = bm25.search("SQLSTATE 40P01 deadlock", top_k=3)
    assert hits
    assert hits[0][0].doc_id == "postgres-replication-deadlocks"


def test_reciprocal_rank_fusion_combines_ranks():
    c1 = Chunk(chunk_id="d1#c0", doc_id="d1", title="D1", source="s", section="S", chunk_index=0, text="alpha")
    c2 = Chunk(chunk_id="d2#c0", doc_id="d2", title="D2", source="s", section="S", chunk_index=0, text="beta")
    c3 = Chunk(chunk_id="d3#c0", doc_id="d3", title="D3", source="s", section="S", chunk_index=0, text="gamma")

    fused = reciprocal_rank_fusion(
        dense_results=[(c1, 0.9), (c2, 0.7)],
        sparse_results=[(c2, 8.2), (c3, 4.1)],
        top_k=3,
        rrf_k=60,
    )
    # c2 appears in both dense (#2) and sparse (#1), so it should beat c1 (#1 dense only)
    assert fused[0].chunk.chunk_id == "d2#c0"
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1
    assert fused[0].rrf_score is not None

    reranked = LexicalOverlapReranker().rerank("beta", fused, top_k=2)
    assert len(reranked) == 2
    assert reranked[0].chunk.chunk_id == "d2#c0"


class _StubLLM(LLMProvider):
    def __init__(self, answer: str) -> None:
        self.answer = answer

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> LLMGeneration:
        return LLMGeneration(answer=self.answer, model_used="stub", prompt_tokens=10, completion_tokens=5)


def test_citation_validation_and_qdrant_doc_deletion():
    settings = Settings(
        embedding_backend="tfidf",
        reranker_backend="lexical",
        vector_store_backend="qdrant",
        qdrant_path=":memory:",
        cache_enabled=False,
    )
    doc = Document(
        doc_id="sample-doc",
        title="Sample Runbook",
        source="sample.md",
        content="# Sample Runbook\nRestart the worker pool on SQLSTATE 40P01.",
    )

    # Hallucinated citation is separated into invalid_citations while valid citation stays
    pipeline = HybridRAGPipeline(
        settings=settings,
        llm=_StubLLM("Restart worker pool [sample-doc#c0] and check [hallucinated-doc#c99]."),
    )
    assert pipeline.ingest_documents([doc], rebuild=True) == 1
    resp = pipeline.query(QueryRequest(query="SQLSTATE 40P01", strategy="hybrid_rrf_rerank", top_k=2))
    assert resp.citations == ["sample-doc#c0"]
    assert resp.invalid_citations == ["hallucinated-doc#c99"]

    # Zero citations must NOT be fabricated from retrieved chunks
    pipeline_no_cite = HybridRAGPipeline(
        settings=settings,
        vector_store=QdrantVectorStore(collection_name="no_cite", vector_size=pipeline.embedder.dimension, path=":memory:"),
        llm=_StubLLM("Restart the worker pool."),
    )
    pipeline_no_cite.ingest_documents([doc], rebuild=True)
    resp_no_cite = pipeline_no_cite.query(QueryRequest(query="SQLSTATE 40P01", strategy="hybrid_rrf_rerank", top_k=2))
    assert resp_no_cite.citations == []
    assert resp_no_cite.invalid_citations == []

    # Qdrant doc deletion removes chunks from both Qdrant and BM25
    assert pipeline.delete_document("sample-doc") == 1
    assert pipeline.vector_store.count() == 0
    assert pipeline.bm25.chunks == []


def test_chunker_preserves_fenced_code_and_tables_and_metadata():
    doc = Document(
        doc_id="code-table-doc",
        title="Code & Table Runbook",
        source="code_table.md",
        metadata={"owner": "Platform SRE Team", "doc_type": "markdown"},
        content=(
            "# Code & Table Runbook\n\n"
            "## Commands\n"
            + ("Intro prose line explaining kubectl diagnostics. " * 6)
            + "\n\n```yaml\napiVersion: v1\nkind: Pod\nspec:\n  dnsConfig:\n    options:\n"
            + "      - name: ndots\n        value: '2'\n```\n\n"
            + "| Code | Meaning | Action |\n| --- | --- | --- |\n"
            + "| 137 | OOMKilled | Raise memory limit |\n| 143 | SIGTERM | Add preStop hook |\n"
        ),
    )
    chunks = chunk_document(doc, chunk_size=180, chunk_overlap=30)
    assert any("```yaml" in c.text and "value: '2'\n```" in c.text for c in chunks)
    assert any("| 137 | OOMKilled | Raise memory limit |" in c.text and "| 143 | SIGTERM | Add preStop hook |" in c.text for c in chunks)
    assert all(c.metadata.get("owner") == "Platform SRE Team" for c in chunks)


def test_loader_extracts_markdown_metadata():
    docs = {d.doc_id: d for d in load_corpus_directory(PROJECT_ROOT / "data" / "corpus")}
    assert docs["k8s-pod-crashloop"].metadata.get("owner") == "Platform SRE Team"
    assert "EKS" in docs["k8s-pod-crashloop"].metadata.get("service_scope", "")
    assert docs["postgres-replication-deadlocks"].metadata.get("doc_type") == "markdown"


def test_bm25_json_persistence_and_sqlite_fts5_filtering(tmp_path: Path):
    chunks = [
        Chunk(
            chunk_id="k8s#c0",
            doc_id="k8s-ingress-dns",
            title="Ingress",
            source="k8s.md",
            section="DNS",
            chunk_index=0,
            text="CoreDNS ndots:5 causes extra lookups.",
            metadata={"owner": "Networking"},
        ),
        Chunk(
            chunk_id="pg#c0",
            doc_id="postgres-replication-deadlocks",
            title="Postgres",
            source="pg.md",
            section="Deadlocks",
            chunk_index=0,
            text="SQLSTATE 40P01 deadlock detected.",
            metadata={"owner": "DBRE"},
        ),
        Chunk(
            chunk_id="redis#c0",
            doc_id="redis-cache-runbook",
            title="Redis",
            source="redis.md",
            section="Eviction",
            chunk_index=0,
            text="Redis allkeys-lru eviction tuning.",
            metadata={"owner": "Storage"},
        ),
    ]

    # Zero-pickle JSON save/load
    bm25 = BM25Retriever()
    bm25.index_chunks(chunks)
    index_file = tmp_path / "bm25_index.json"
    bm25.save(index_file)
    assert index_file.read_text(encoding="utf-8").lstrip().startswith("{")

    reloaded = BM25Retriever()
    assert reloaded.load(index_file) is True
    assert len(reloaded.search("ndots:5", top_k=5, filters={"owner": "DBRE"})) == 0
    assert reloaded.search("ndots:5", top_k=5, filters={"owner": "Networking"})[0][0].chunk_id == "k8s#c0"

    # SQLite FTS5 retriever
    fts = SQLiteFTS5Retriever(db_path=tmp_path / "fts.db")
    fts.index_chunks(chunks)
    hits = fts.search("ndots:5", top_k=5, filters={"owner": "Networking"})
    assert len(hits) == 1
    assert hits[0][0].chunk_id == "k8s#c0"
    assert fts.delete_by_doc_id("k8s-ingress-dns") == 1
    assert fts.search("ndots:5", top_k=5) == []
    fts.close()


def test_query_expansion_metadata_filtering_and_refusal():
    expanded = expand_technical_query("k8s oom")
    assert "kubernetes" in expanded
    assert "137" in expanded

    settings = Settings(
        embedding_backend="tfidf",
        reranker_backend="lexical",
        vector_store_backend="qdrant",
        qdrant_path=":memory:",
        cache_enabled=False,
        query_expansion_enabled=True,
    )
    docs = [
        Document(
            doc_id="k8s-doc",
            title="Kubernetes Runbook",
            source="k8s.md",
            metadata={"owner": "Platform SRE"},
            content="# Kubernetes Runbook\nExit Code 137 OOMKilled happens when limits.memory is exceeded.",
        ),
        Document(
            doc_id="pg-doc",
            title="Postgres Runbook",
            source="pg.md",
            metadata={"owner": "DBRE"},
            content="# Postgres Runbook\nSQLSTATE 40P01 deadlock troubleshooting.",
        ),
    ]
    pipeline = HybridRAGPipeline(settings=settings)
    pipeline.ingest_documents(docs, rebuild=True)

    # Filtered query hits only matching owner
    resp_filtered = pipeline.query(
        QueryRequest(query="k8s oom", strategy="hybrid_rrf_rerank", top_k=5, filters={"owner": "Platform SRE"})
    )
    assert resp_filtered.insufficient_context is False
    assert resp_filtered.expanded_query is not None
    assert all(rc.chunk.doc_id == "k8s-doc" for rc in resp_filtered.retrieved_chunks)

    # High min_score triggers clean refusal without calling LLM
    resp_refused = pipeline.query(
        QueryRequest(query="SQLSTATE 40P01", strategy="hybrid_rrf_rerank", top_k=5, min_score=999.0)
    )
    assert resp_refused.insufficient_context is True
    assert resp_refused.citations == []
    assert resp_refused.model_used == "none"
    assert resp_refused.estimated_cost_usd == 0.0


def test_condense_follow_up_query():
    history = [
        ChatTurn(role="user", content="What causes Exit Code 137 OOMKilled in Kubernetes?"),
        ChatTurn(role="assistant", content="Container RSS exceeded limits.memory."),
    ]
    condensed = condense_follow_up_query("How do I fix that in Helm?", history)
    assert "137" in condensed
    assert "oomkilled" in condensed
    assert "kubernetes" in condensed
