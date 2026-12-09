"""Hybrid retrieval, fusion, reranking, and orchestration."""

from hybrid_rag.retrieval.embeddings import Embedder, FastHashEmbedder, HuggingFaceEmbedder, build_embedder
from hybrid_rag.retrieval.fusion import deduplicate_and_mmr, reciprocal_rank_fusion
from hybrid_rag.retrieval.pipeline import HybridRAGPipeline
from hybrid_rag.retrieval.query_rewriter import (
    condense_follow_up_query,
    expand_technical_query,
    generate_hypothetical_passage,
    generate_multi_queries,
    infer_metadata_filters,
)
from hybrid_rag.retrieval.reranker import (
    CrossEncoderReranker,
    LexicalOverlapReranker,
    NoOpReranker,
    Reranker,
    build_reranker,
)
from hybrid_rag.retrieval.sparse import BM25Retriever, SQLiteFTS5Retriever, build_sparse_retriever, tokenize_technical
from hybrid_rag.retrieval.vector_store import InMemoryVectorStore, QdrantVectorStore, VectorStore

__all__ = [
    "BM25Retriever",
    "CrossEncoderReranker",
    "Embedder",
    "FastHashEmbedder",
    "HuggingFaceEmbedder",
    "HybridRAGPipeline",
    "InMemoryVectorStore",
    "LexicalOverlapReranker",
    "NoOpReranker",
    "QdrantVectorStore",
    "Reranker",
    "SQLiteFTS5Retriever",
    "VectorStore",
    "build_embedder",
    "build_reranker",
    "build_sparse_retriever",
    "condense_follow_up_query",
    "deduplicate_and_mmr",
    "expand_technical_query",
    "generate_hypothetical_passage",
    "generate_multi_queries",
    "infer_metadata_filters",
    "reciprocal_rank_fusion",
    "tokenize_technical",
]
