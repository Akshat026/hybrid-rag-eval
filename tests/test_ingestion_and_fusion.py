"""Unit tests for ingestion, technical BM25 tokenization, RRF fusion, and reranking."""

import json
from pathlib import Path

from hybrid_rag.config import PROJECT_ROOT, Settings
from hybrid_rag.generation.llm import LLMGeneration, LLMProvider
from hybrid_rag.ingestion import chunk_document, load_corpus_directory, load_document_from_bytes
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


def test_json_and_pdf_document_loading():
    json_payload = json.dumps({
        "doc_id": "custom-json-sop",
        "title": "JSON Incident SOP",
        "content": "# JSON Incident SOP\nEscalate SEV-1 outages within 5 minutes.",
        "metadata": {"owner": "Incident Command", "tier": "0"},
    }).encode("utf-8")
    doc_json = load_document_from_bytes("incident.json", json_payload)
    assert doc_json.doc_id == "custom-json-sop"
    assert doc_json.doc_type == "json"
    assert doc_json.metadata["owner"] == "Incident Command"
    assert doc_json.metadata["tier"] == "0"

    raw_json_obj = load_document_from_bytes("raw.json", b'{"service": "payments", "sla": "99.99%"}')
    assert raw_json_obj.doc_type == "json"
    assert "payments" in raw_json_obj.content

    minimal_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n"
        b"2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n"
        b"3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>endobj\n"
        b"4 0 obj<< /Length 44 >>stream\nBT /F1 12 Tf 10 100 Td (Exit Code 137) Tj ET\nendstream\nendobj\n"
        b"5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000241 00000 n \n0000000334 00000 n \n"
        b"trailer<< /Size 6 /Root 1 0 R >>\nstartxref\n404\n%%EOF"
    )
    doc_pdf = load_document_from_bytes("k8s_notes.pdf", minimal_pdf)
    assert doc_pdf.doc_type == "pdf"
    assert "Exit Code 137" in doc_pdf.content


def test_qdrant_disk_persistence_and_bm25_hydration(tmp_path: Path):
    q_dir = tmp_path / "qdrant_db"
    bm25_file = tmp_path / "bm25_index.json"
    settings = Settings(
        embedding_backend="tfidf",
        reranker_backend="lexical",
        vector_store_backend="qdrant",
        qdrant_path=str(q_dir),
        bm25_index_path=str(bm25_file),
        cache_enabled=False,
    )
    docs = [
        Document(
            doc_id="persist-doc",
            title="Persistence Runbook",
            source="persist.md",
            content="# Persistence Runbook\nVerify Qdrant WAL and SQLSTATE 40P01 recovery.",
        )
    ]

    p1 = HybridRAGPipeline(settings=settings)
    assert p1.ingest_documents(docs, rebuild=True) == 1
    assert bm25_file.exists()
    p1.vector_store.client.close()

    # Re-open from disk with a fresh pipeline and confirm BM25 hydrates automatically
    p2 = HybridRAGPipeline(settings=settings)
    assert p2.ensure_corpus_loaded() == 1
    assert len(p2.bm25.chunks) == 1
    resp = p2.query(QueryRequest(query="SQLSTATE 40P01", strategy="hybrid_rrf_rerank", top_k=1))
    assert resp.retrieved_chunks[0].chunk.doc_id == "persist-doc"
    p2.vector_store.client.close()


def test_token_chunk_unit_html_loader_rich_filters_and_qdrant_sparse():
    # Token-based chunking
    doc = Document(
        doc_id="tok-doc",
        title="Token Runbook",
        source="tok.md",
        metadata={"owner": "Platform SRE Team", "service_scope": "EKS 1.30 CoreDNS"},
        content="# Token Runbook\n" + ("kubectl describe pod OOMKilled limits.memory " * 30),
    )
    tok_chunks = chunk_document(doc, chunk_size=40, chunk_overlap=8, chunk_unit="tokens")
    assert len(tok_chunks) >= 2

    # HTML document loader
    html_bytes = b"<html><head><title>Edge Guide</title><script>var secret=1;</script></head><body><h1>Edge Guide</h1><p>Fix HTTP 502 keep-alive.</p></body></html>"
    html_doc = load_document_from_bytes("edge.html", html_bytes)
    assert html_doc.doc_type == "html"
    assert html_doc.title == "Edge Guide"
    assert "Fix HTTP 502 keep-alive." in html_doc.content
    assert "secret" not in html_doc.content

    # Richer metadata filters (list IN + __contains) + Qdrant native sparse vectors
    settings = Settings(
        embedding_backend="tfidf",
        reranker_backend="lexical",
        vector_store_backend="qdrant",
        qdrant_path=":memory:",
        qdrant_sparse_enabled=True,
        cache_enabled=True,
        cache_backend="qdrant",
    )
    pipeline = HybridRAGPipeline(settings=settings)
    doc2 = Document(
        doc_id="pg-doc",
        title="Postgres Runbook",
        source="pg.md",
        metadata={"owner": "DBRE", "service_scope": "PostgreSQL 16 Primary"},
        content="# Postgres Runbook\nSQLSTATE 40P01 deadlock troubleshooting.",
    )
    pipeline.ingest_documents([doc, doc2], rebuild=True)

    resp_in = pipeline.query(
        QueryRequest(query="OOMKilled", strategy="hybrid_rrf_rerank", filters={"doc_id": ["tok-doc", "other"]})
    )
    assert resp_in.retrieved_chunks and all(rc.chunk.doc_id == "tok-doc" for rc in resp_in.retrieved_chunks)

    resp_contains = pipeline.query(
        QueryRequest(
            query="40P01 deadlock",
            strategy="hybrid_rrf",
            filters={"service_scope__contains": "PostgreSQL"},
        )
    )
    assert resp_contains.retrieved_chunks and all(rc.chunk.doc_id == "pg-doc" for rc in resp_contains.retrieved_chunks)
