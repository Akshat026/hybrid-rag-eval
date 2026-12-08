"""Unit tests for ingestion, technical BM25 tokenization, RRF fusion, and reranking."""

from hybrid_rag.config import PROJECT_ROOT, Settings
from hybrid_rag.generation.llm import LLMGeneration, LLMProvider
from hybrid_rag.ingestion import chunk_document, load_corpus_directory
from hybrid_rag.models import Chunk, Document, QueryRequest, RetrievedChunk
from hybrid_rag.retrieval import (
    BM25Retriever,
    HybridRAGPipeline,
    LexicalOverlapReranker,
    reciprocal_rank_fusion,
    tokenize_technical,
)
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
