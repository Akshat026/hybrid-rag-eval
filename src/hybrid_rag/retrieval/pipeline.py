"""End-to-end Hybrid RAG pipeline orchestrating caching, retrieval, RRF, reranking, and generation."""

from __future__ import annotations

import re
import time

from hybrid_rag.cache import SemanticCache
from hybrid_rag.config import Settings, estimate_cost_usd
from hybrid_rag.generation import LLMProvider, build_llm_provider
from hybrid_rag.ingestion import chunk_documents, load_corpus_directory
from hybrid_rag.models import (
    Chunk,
    Document,
    QueryRequest,
    QueryResponse,
    RetrievalStrategy,
    RetrievedChunk,
    StageLatency,
)
from hybrid_rag.retrieval.embeddings import Embedder, build_embedder
from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion
from hybrid_rag.retrieval.query_rewriter import expand_technical_query
from hybrid_rag.retrieval.reranker import Reranker, build_reranker
from hybrid_rag.retrieval.sparse import BM25Retriever, SQLiteFTS5Retriever, build_sparse_retriever
from hybrid_rag.retrieval.vector_store import InMemoryVectorStore, QdrantVectorStore, VectorStore

_CITATION_RE = re.compile(r"\[([a-zA-Z0-9_-]+#c\d+)\]")


class HybridRAGPipeline:
    """Configurable Hybrid Search + Reranking + Semantic Cache RAG pipeline."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        bm25: BM25Retriever | SQLiteFTS5Retriever | None = None,
        reranker: Reranker | None = None,
        llm: LLMProvider | None = None,
        cache: SemanticCache | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.embedder = embedder or build_embedder(
            self.settings.embedding_backend,
            self.settings.embedding_model,
        )

        if vector_store is not None:
            self.vector_store = vector_store
        elif self.settings.vector_store_backend == "qdrant":
            self.vector_store = QdrantVectorStore(
                collection_name=self.settings.qdrant_collection,
                vector_size=self.embedder.dimension,
                path=self.settings.qdrant_path,
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
            )
        else:
            self.vector_store = InMemoryVectorStore()

        self.bm25 = bm25 or build_sparse_retriever(
            backend=self.settings.sparse_backend,
            fts5_db_path=self.settings.fts5_db_path,
        )
        self.reranker = reranker or build_reranker(
            self.settings.reranker_backend,
            self.settings.reranker_model,
        )
        self.llm = llm or build_llm_provider(self.settings)
        self.cache = cache or (
            SemanticCache(
                db_path=self.settings.cache_db_path,
                similarity_threshold=self.settings.cache_similarity_threshold,
                namespace=self._cache_namespace(),
                ttl_seconds=self.settings.cache_ttl_seconds,
                max_entries=self.settings.cache_max_entries,
            )
            if self.settings.cache_enabled
            else None
        )

    def _cache_namespace(self) -> str:
        """Build a cache namespace isolating entries by active embedding, reranker, and LLM config."""
        llm_model = {
            "mock": "mock",
            "gemini": self.settings.gemini_model,
            "openai": self.settings.openai_model,
            "ollama": self.settings.ollama_model,
        }.get(self.settings.llm_provider, self.settings.llm_provider)
        return (
            f"embed={self.settings.embedding_backend}:{self.settings.embedding_model}"
            f"|sparse={self.settings.sparse_backend}"
            f"|rerank={self.settings.reranker_backend}:{self.settings.reranker_model}"
            f"|llm={self.settings.llm_provider}:{llm_model}"
        )

    def ensure_corpus_loaded(self) -> int:
        """Load bundled corpus if index is empty, or hydrate BM25 from disk/vector store."""
        if self.vector_store.count() > 0:
            if not self.bm25.chunks:
                if not self.bm25.load(self.settings.bm25_index_path):
                    self.bm25.index_chunks(self.vector_store.list_chunks())
            return self.vector_store.count()

        docs = load_corpus_directory(self.settings.corpus_dir)
        if not docs:
            return 0
        return self.ingest_documents(docs, rebuild=False)

    def ingest_documents(self, docs: list[Document], rebuild: bool = False) -> int:
        """Chunk, embed, and index documents into both Qdrant/VectorStore and BM25."""
        if rebuild:
            self.vector_store.clear()
            self.bm25.index_chunks([])
        else:
            for doc_id in {doc.doc_id for doc in docs}:
                self.vector_store.delete_by_doc_id(doc_id)
                self.bm25.delete_by_doc_id(doc_id)

        chunks: list[Chunk] = chunk_documents(
            docs,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            if not rebuild and self.settings.vector_store_backend == "qdrant" and self.settings.qdrant_path != ":memory:":
                self.bm25.save(self.settings.bm25_index_path)
            return 0

        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.vector_store.upsert(chunks, embeddings)
        if rebuild:
            self.bm25.index_chunks(chunks)
        else:
            self.bm25.upsert_chunks(chunks)

        if self.settings.vector_store_backend == "qdrant" and self.settings.qdrant_path != ":memory:":
            self.bm25.save(self.settings.bm25_index_path)

        if self.cache is not None:
            self.cache.clear()
        return len(chunks)

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks for doc_id from both vector store and BM25, and invalidate cache."""
        vec_removed = self.vector_store.delete_by_doc_id(doc_id)
        bm25_removed = self.bm25.delete_by_doc_id(doc_id)
        removed = max(vec_removed, bm25_removed)
        if removed:
            if self.settings.vector_store_backend == "qdrant" and self.settings.qdrant_path != ":memory:":
                self.bm25.save(self.settings.bm25_index_path)
            if self.cache is not None:
                self.cache.clear()
        return removed

    def retrieve(
        self,
        query: str,
        strategy: RetrievalStrategy = "hybrid_rrf_rerank",
        top_k: int | None = None,
        query_vector: list[float] | None = None,
        filters: dict[str, str] | None = None,
        expand_query: bool | None = None,
    ) -> tuple[list[RetrievedChunk], StageLatency]:
        """Execute retrieval according to the requested strategy and return stage timings."""
        k = top_k or self.settings.top_k
        cand_k = max(self.settings.candidate_k, k * 3)
        lat = StageLatency()

        should_expand = self.settings.query_expansion_enabled if expand_query is None else expand_query
        retrieval_query = expand_technical_query(query) if should_expand else query

        retrieval_vector = query_vector
        if strategy != "sparse_only" and (retrieval_vector is None or retrieval_query != query):
            t0 = time.perf_counter()
            retrieval_vector = self.embedder.embed_query(retrieval_query)
            lat.embed_query_ms = round((time.perf_counter() - t0) * 1000, 3)

        dense_results: list[tuple[Chunk, float]] = []
        sparse_results: list[tuple[Chunk, float]] = []

        if strategy in {"dense_only", "hybrid_rrf", "hybrid_rrf_rerank"}:
            t0 = time.perf_counter()
            dense_results = self.vector_store.search(retrieval_vector or [], top_k=cand_k, filters=filters)
            lat.dense_search_ms = round((time.perf_counter() - t0) * 1000, 3)

        if strategy in {"sparse_only", "hybrid_rrf", "hybrid_rrf_rerank"}:
            t0 = time.perf_counter()
            sparse_results = self.bm25.search(retrieval_query, top_k=cand_k, filters=filters)
            lat.sparse_search_ms = round((time.perf_counter() - t0) * 1000, 3)

        if strategy == "dense_only":
            results = [
                RetrievedChunk(
                    chunk=chunk,
                    final_score=round(score, 6),
                    dense_score=round(score, 6),
                    dense_rank=rank,
                )
                for rank, (chunk, score) in enumerate(dense_results[:k], start=1)
            ]
            return results, lat

        if strategy == "sparse_only":
            results = [
                RetrievedChunk(
                    chunk=chunk,
                    final_score=round(score, 6),
                    sparse_score=round(score, 6),
                    sparse_rank=rank,
                )
                for rank, (chunk, score) in enumerate(sparse_results[:k], start=1)
            ]
            return results, lat

        t0 = time.perf_counter()
        fused = reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
            top_k=cand_k if strategy == "hybrid_rrf_rerank" else k,
            rrf_k=self.settings.rrf_k,
            dense_weight=self.settings.dense_weight,
            sparse_weight=self.settings.sparse_weight,
        )
        lat.fusion_ms = round((time.perf_counter() - t0) * 1000, 3)

        if strategy == "hybrid_rrf":
            return fused[:k], lat

        t0 = time.perf_counter()
        reranked = self.reranker.rerank(query, fused, top_k=k)
        lat.rerank_ms = round((time.perf_counter() - t0) * 1000, 3)
        return reranked, lat

    def query(self, request: QueryRequest) -> QueryResponse:
        """Run full RAG flow: embed -> semantic cache -> retrieve -> threshold -> generate -> cache."""
        t_start = time.perf_counter()
        lat = StageLatency()
        query_vector: list[float] | None = None

        should_expand = self.settings.query_expansion_enabled if request.expand_query is None else request.expand_query
        retrieval_query = expand_technical_query(request.query) if should_expand else request.query
        effective_min_score = request.min_score if request.min_score is not None else self.settings.min_relevance_score

        cache_filters: dict[str, str] = dict(request.filters or {})
        cache_filters["__expand"] = str(should_expand)
        if effective_min_score is not None:
            cache_filters["__min_score"] = str(effective_min_score)

        if (self.cache is not None and request.use_cache) or request.strategy != "sparse_only":
            t0 = time.perf_counter()
            query_vector = self.embedder.embed_query(request.query)
            lat.embed_query_ms = round((time.perf_counter() - t0) * 1000, 3)

        if self.cache is not None and request.use_cache and query_vector is not None:
            t0 = time.perf_counter()
            hit = self.cache.lookup(
                query_vector,
                strategy=request.strategy,
                top_k=request.top_k,
                filters=cache_filters,
            )
            lat.cache_lookup_ms = round((time.perf_counter() - t0) * 1000, 3)
            if hit is not None:
                cached_resp, sim = hit
                lat.total_ms = round((time.perf_counter() - t_start) * 1000, 3)
                return cached_resp.model_copy(
                    update={
                        "query": request.query,
                        "cache_hit": True,
                        "cache_similarity": sim,
                        "estimated_cost_usd": 0.0,
                        "latency": lat,
                    }
                )

        chunks, ret_lat = self.retrieve(
            query=request.query,
            strategy=request.strategy,
            top_k=request.top_k,
            query_vector=query_vector,
            filters=request.filters,
            expand_query=should_expand,
        )
        if ret_lat.embed_query_ms > 0:
            lat.embed_query_ms = round(lat.embed_query_ms + ret_lat.embed_query_ms, 3)
        lat.dense_search_ms = ret_lat.dense_search_ms
        lat.sparse_search_ms = ret_lat.sparse_search_ms
        lat.fusion_ms = ret_lat.fusion_ms
        lat.rerank_ms = ret_lat.rerank_ms

        if effective_min_score is not None:
            chunks = [rc for rc in chunks if rc.final_score >= effective_min_score]

        expanded_query = retrieval_query if retrieval_query != request.query else None

        if not chunks:
            lat.total_ms = round((time.perf_counter() - t_start) * 1000, 3)
            return QueryResponse(
                query=request.query,
                expanded_query=expanded_query,
                strategy=request.strategy,
                answer="Insufficient relevant runbook context found to answer this question reliably.",
                citations=[],
                invalid_citations=[],
                insufficient_context=True,
                retrieved_chunks=[],
                cache_hit=False,
                cache_similarity=None,
                model_used="none",
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                latency=lat,
            )

        t0 = time.perf_counter()
        gen = self.llm.generate(request.query, chunks)
        lat.generation_ms = round((time.perf_counter() - t0) * 1000, 3)
        lat.total_ms = round((time.perf_counter() - t_start) * 1000, 3)

        valid_chunk_ids = {rc.chunk.chunk_id for rc in chunks}
        raw_citations = sorted(set(_CITATION_RE.findall(gen.answer)))
        citations = [cid for cid in raw_citations if cid in valid_chunk_ids]
        invalid_citations = [cid for cid in raw_citations if cid not in valid_chunk_ids]

        cost_usd = estimate_cost_usd(gen.model_used, gen.prompt_tokens, gen.completion_tokens)
        response = QueryResponse(
            query=request.query,
            expanded_query=expanded_query,
            strategy=request.strategy,
            answer=gen.answer,
            citations=citations,
            invalid_citations=invalid_citations,
            insufficient_context=False,
            retrieved_chunks=chunks,
            cache_hit=False,
            cache_similarity=None,
            model_used=gen.model_used,
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=gen.completion_tokens,
            estimated_cost_usd=cost_usd,
            latency=lat,
        )

        if self.cache is not None and request.use_cache and query_vector is not None:
            self.cache.store(
                query=request.query,
                query_vector=query_vector,
                strategy=request.strategy,
                top_k=request.top_k,
                response=response,
                filters=cache_filters,
            )

        return response

    def corpus_summary(self) -> list[dict[str, str | int | dict[str, str]]]:
        """Summarize indexed documents, chunk counts, and metadata."""
        by_doc: dict[str, dict[str, str | int | dict[str, str]]] = {}
        for chunk in self.bm25.chunks or self.vector_store.list_chunks():
            entry = by_doc.get(chunk.doc_id)
            if entry is None:
                by_doc[chunk.doc_id] = {
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "source": chunk.source,
                    "chunks": 1,
                    "metadata": dict(chunk.metadata),
                }
            else:
                entry["chunks"] = int(entry["chunks"]) + 1
        return sorted(by_doc.values(), key=lambda x: str(x["doc_id"]))
