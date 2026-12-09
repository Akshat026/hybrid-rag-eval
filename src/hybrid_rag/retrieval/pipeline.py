"""End-to-end Hybrid RAG pipeline orchestrating caching, retrieval, RRF, reranking, and generation."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

from hybrid_rag.cache import QdrantSemanticCache, SemanticCache
from hybrid_rag.config import Settings, estimate_cost_usd
from hybrid_rag.generation import LLMProvider, build_llm_provider
from hybrid_rag.generation.llm import SYSTEM_PROMPT, _build_context_block, _estimate_tokens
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
from hybrid_rag.retrieval.query_rewriter import condense_follow_up_query, expand_technical_query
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
        cache: SemanticCache | QdrantSemanticCache | None = None,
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
                enable_sparse=self.settings.qdrant_sparse_enabled,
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
        if cache is not None:
            self.cache: SemanticCache | QdrantSemanticCache | None = cache
        elif not self.settings.cache_enabled:
            self.cache = None
        elif self.settings.cache_backend == "qdrant":
            cache_qdrant_path = (
                ":memory:"
                if self.settings.qdrant_path == ":memory:"
                else str(Path(self.settings.qdrant_path).with_name("qdrant_cache_db"))
            )
            self.cache = QdrantSemanticCache(
                vector_size=self.embedder.dimension,
                collection_name=f"{self.settings.qdrant_collection}_cache",
                similarity_threshold=self.settings.cache_similarity_threshold,
                namespace=self._cache_namespace(),
                ttl_seconds=self.settings.cache_ttl_seconds,
                path=cache_qdrant_path,
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
            )
        else:
            self.cache = SemanticCache(
                db_path=self.settings.cache_db_path,
                similarity_threshold=self.settings.cache_similarity_threshold,
                namespace=self._cache_namespace(),
                ttl_seconds=self.settings.cache_ttl_seconds,
                max_entries=self.settings.cache_max_entries,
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
            chunk_unit=self.settings.chunk_unit,
        )
        if not chunks:
            if not rebuild and self.settings.vector_store_backend == "qdrant" and self.settings.qdrant_path != ":memory:":
                self.bm25.save(self.settings.bm25_index_path)
            return 0

        texts_to_embed = [
            f"{c.title} | {c.section}\n{c.text}" if self.settings.contextual_embeddings else c.text
            for c in chunks
        ]
        embeddings = self.embedder.embed_documents(texts_to_embed)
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
        filters: dict[str, str | list[str]] | None = None,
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

        if (
            self.settings.qdrant_sparse_enabled
            and isinstance(self.vector_store, QdrantVectorStore)
            and self.vector_store.enable_sparse
            and strategy in {"hybrid_rrf", "hybrid_rrf_rerank"}
        ):
            t0 = time.perf_counter()
            native_hits = self.vector_store.hybrid_search(
                query_vector=retrieval_vector or [],
                query_text=retrieval_query,
                top_k=cand_k if strategy == "hybrid_rrf_rerank" else k,
                filters=filters,
            )
            lat.fusion_ms = round((time.perf_counter() - t0) * 1000, 3)
            fused = [
                RetrievedChunk(chunk=chunk, final_score=round(score, 6), rrf_score=round(score, 6))
                for chunk, score in native_hits
            ]
            if strategy == "hybrid_rrf":
                return fused[:k], lat
            t0 = time.perf_counter()
            reranked = self.reranker.rerank(query, fused, top_k=k)
            lat.rerank_ms = round((time.perf_counter() - t0) * 1000, 3)
            return reranked, lat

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

    def _prepare_query(
        self,
        request: QueryRequest,
    ) -> tuple[
        QueryResponse | None,
        list[RetrievedChunk],
        StageLatency,
        list[float] | None,
        dict[str, str | list[str]],
        str | None,
        str | None,
        float,
    ]:
        """Run condensation, cache lookup, expansion, retrieval, and threshold checks."""
        t_start = time.perf_counter()
        lat = StageLatency()
        query_vector: list[float] | None = None

        trimmed_history = request.history[-self.settings.max_history_turns :] if request.history else []
        effective_query = condense_follow_up_query(request.query, trimmed_history)
        condensed_query = effective_query if effective_query != request.query else None

        should_expand = self.settings.query_expansion_enabled if request.expand_query is None else request.expand_query
        retrieval_query = expand_technical_query(effective_query) if should_expand else effective_query
        expanded_query = retrieval_query if retrieval_query != effective_query else None
        effective_min_score = request.min_score if request.min_score is not None else self.settings.min_relevance_score

        cache_filters: dict[str, str | list[str]] = dict(request.filters or {})
        cache_filters["__expand"] = str(should_expand)
        if effective_min_score is not None:
            cache_filters["__min_score"] = str(effective_min_score)
        if trimmed_history:
            hist_blob = "|".join(f"{t.role}:{t.content}" for t in trimmed_history)
            cache_filters["__history"] = hashlib.sha256(hist_blob.encode("utf-8")).hexdigest()[:16]

        if (self.cache is not None and request.use_cache) or request.strategy != "sparse_only":
            t0 = time.perf_counter()
            query_vector = self.embedder.embed_query(effective_query)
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
                ready = cached_resp.model_copy(
                    update={
                        "query": request.query,
                        "condensed_query": condensed_query,
                        "session_id": request.session_id,
                        "cache_hit": True,
                        "cache_similarity": sim,
                        "estimated_cost_usd": 0.0,
                        "latency": lat,
                    }
                )
                return ready, ready.retrieved_chunks, lat, query_vector, cache_filters, condensed_query, expanded_query, t_start

        chunks, ret_lat = self.retrieve(
            query=effective_query,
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

        if not chunks:
            lat.total_ms = round((time.perf_counter() - t_start) * 1000, 3)
            refusal = QueryResponse(
                query=request.query,
                condensed_query=condensed_query,
                expanded_query=expanded_query,
                session_id=request.session_id,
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
            return refusal, [], lat, query_vector, cache_filters, condensed_query, expanded_query, t_start

        return None, chunks, lat, query_vector, cache_filters, condensed_query, expanded_query, t_start

    def _finalize_response(
        self,
        request: QueryRequest,
        chunks: list[RetrievedChunk],
        answer: str,
        model_used: str,
        prompt_tokens: int,
        completion_tokens: int,
        lat: StageLatency,
        query_vector: list[float] | None,
        cache_filters: dict[str, str | list[str]],
        condensed_query: str | None,
        expanded_query: str | None,
    ) -> QueryResponse:
        valid_chunk_ids = {rc.chunk.chunk_id for rc in chunks}
        raw_citations = sorted(set(_CITATION_RE.findall(answer)))
        citations = [cid for cid in raw_citations if cid in valid_chunk_ids]
        invalid_citations = [cid for cid in raw_citations if cid not in valid_chunk_ids]

        cost_usd = estimate_cost_usd(model_used, prompt_tokens, completion_tokens)
        response = QueryResponse(
            query=request.query,
            condensed_query=condensed_query,
            expanded_query=expanded_query,
            session_id=request.session_id,
            strategy=request.strategy,
            answer=answer,
            citations=citations,
            invalid_citations=invalid_citations,
            insufficient_context=False,
            retrieved_chunks=chunks,
            cache_hit=False,
            cache_similarity=None,
            model_used=model_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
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

    def query(self, request: QueryRequest) -> QueryResponse:
        """Run full RAG flow: condense -> cache -> retrieve -> threshold -> generate -> cache."""
        ready, chunks, lat, query_vector, cache_filters, condensed_query, expanded_query, t_start = (
            self._prepare_query(request)
        )
        if ready is not None:
            return ready

        trimmed_history = request.history[-self.settings.max_history_turns :] if request.history else None
        t0 = time.perf_counter()
        gen = (
            self.llm.generate(request.query, chunks, history=trimmed_history)
            if trimmed_history
            else self.llm.generate(request.query, chunks)
        )
        lat.generation_ms = round((time.perf_counter() - t0) * 1000, 3)
        lat.total_ms = round((time.perf_counter() - t_start) * 1000, 3)

        return self._finalize_response(
            request=request,
            chunks=chunks,
            answer=gen.answer,
            model_used=gen.model_used,
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=gen.completion_tokens,
            lat=lat,
            query_vector=query_vector,
            cache_filters=cache_filters,
            condensed_query=condensed_query,
            expanded_query=expanded_query,
        )

    def query_stream(self, request: QueryRequest) -> Iterator[dict[str, object]]:
        """Stream retrieval metadata first, followed by token deltas and final QueryResponse."""
        ready, chunks, lat, query_vector, cache_filters, condensed_query, expanded_query, t_start = (
            self._prepare_query(request)
        )

        yield {
            "event": "metadata",
            "data": {
                "query": request.query,
                "condensed_query": condensed_query,
                "expanded_query": expanded_query,
                "session_id": request.session_id,
                "strategy": request.strategy,
                "cache_hit": ready.cache_hit if ready is not None else False,
                "cache_similarity": ready.cache_similarity if ready is not None else None,
                "insufficient_context": ready.insufficient_context if ready is not None else False,
                "retrieved_chunks": [rc.model_dump() for rc in chunks],
                "latency": lat.model_dump(),
            },
        }

        if ready is not None:
            if ready.answer:
                yield {"event": "token", "data": {"text": ready.answer}}
            yield {"event": "done", "data": ready.model_dump()}
            return

        trimmed_history = request.history[-self.settings.max_history_turns :] if request.history else None
        t0 = time.perf_counter()
        answer_parts: list[str] = []
        stream_iter = (
            self.llm.stream_generate(request.query, chunks, history=trimmed_history)
            if trimmed_history
            else self.llm.stream_generate(request.query, chunks)
        )
        for delta in stream_iter:
            if delta:
                answer_parts.append(delta)
                yield {"event": "token", "data": {"text": delta}}

        answer = "".join(answer_parts).strip() or "No answer generated."
        lat.generation_ms = round((time.perf_counter() - t0) * 1000, 3)
        lat.total_ms = round((time.perf_counter() - t_start) * 1000, 3)

        model_used = {
            "mock": "mock",
            "gemini": self.settings.gemini_model,
            "openai": self.settings.openai_model,
            "ollama": "ollama",
        }.get(self.settings.llm_provider, self.settings.llm_provider)
        if not (
            (self.settings.llm_provider == "gemini" and self.settings.gemini_api_key)
            or (self.settings.llm_provider == "openai" and self.settings.openai_api_key)
            or self.settings.llm_provider == "ollama"
        ):
            model_used = getattr(self.llm, "model", "mock") if self.settings.llm_provider != "mock" else "mock"

        prompt_text = f"{SYSTEM_PROMPT}\n\n{request.query}\n\n{_build_context_block(chunks)}"
        response = self._finalize_response(
            request=request,
            chunks=chunks,
            answer=answer,
            model_used=model_used,
            prompt_tokens=_estimate_tokens(prompt_text),
            completion_tokens=_estimate_tokens(answer),
            lat=lat,
            query_vector=query_vector,
            cache_filters=cache_filters,
            condensed_query=condensed_query,
            expanded_query=expanded_query,
        )
        yield {"event": "done", "data": response.model_dump()}

    async def aquery(self, request: QueryRequest) -> QueryResponse:
        """Async RAG flow using non-blocking LLM generation."""
        import asyncio

        ready, chunks, lat, query_vector, cache_filters, condensed_query, expanded_query, t_start = (
            await asyncio.to_thread(self._prepare_query, request)
        )
        if ready is not None:
            return ready

        trimmed_history = request.history[-self.settings.max_history_turns :] if request.history else None
        t0 = time.perf_counter()
        gen = (
            await self.llm.agenerate(request.query, chunks, history=trimmed_history)
            if trimmed_history
            else await self.llm.agenerate(request.query, chunks)
        )
        lat.generation_ms = round((time.perf_counter() - t0) * 1000, 3)
        lat.total_ms = round((time.perf_counter() - t_start) * 1000, 3)

        return await asyncio.to_thread(
            self._finalize_response,
            request,
            chunks,
            gen.answer,
            gen.model_used,
            gen.prompt_tokens,
            gen.completion_tokens,
            lat,
            query_vector,
            cache_filters,
            condensed_query,
            expanded_query,
        )

    async def aquery_stream(self, request: QueryRequest) -> AsyncIterator[dict[str, object]]:
        """Async SSE stream yielding retrieval metadata, token deltas, and final QueryResponse."""
        import asyncio

        ready, chunks, lat, query_vector, cache_filters, condensed_query, expanded_query, t_start = (
            await asyncio.to_thread(self._prepare_query, request)
        )

        yield {
            "event": "metadata",
            "data": {
                "query": request.query,
                "condensed_query": condensed_query,
                "expanded_query": expanded_query,
                "session_id": request.session_id,
                "strategy": request.strategy,
                "cache_hit": ready.cache_hit if ready is not None else False,
                "cache_similarity": ready.cache_similarity if ready is not None else None,
                "insufficient_context": ready.insufficient_context if ready is not None else False,
                "retrieved_chunks": [rc.model_dump() for rc in chunks],
                "latency": lat.model_dump(),
            },
        }

        if ready is not None:
            if ready.answer:
                yield {"event": "token", "data": {"text": ready.answer}}
            yield {"event": "done", "data": ready.model_dump()}
            return

        trimmed_history = request.history[-self.settings.max_history_turns :] if request.history else None
        t0 = time.perf_counter()
        answer_parts: list[str] = []
        stream_iter = (
            self.llm.astream_generate(request.query, chunks, history=trimmed_history)
            if trimmed_history
            else self.llm.astream_generate(request.query, chunks)
        )
        async for delta in stream_iter:
            if delta:
                answer_parts.append(delta)
                yield {"event": "token", "data": {"text": delta}}

        answer = "".join(answer_parts).strip() or "No answer generated."
        lat.generation_ms = round((time.perf_counter() - t0) * 1000, 3)
        lat.total_ms = round((time.perf_counter() - t_start) * 1000, 3)

        model_used = {
            "mock": "mock",
            "gemini": self.settings.gemini_model,
            "openai": self.settings.openai_model,
            "ollama": "ollama",
        }.get(self.settings.llm_provider, self.settings.llm_provider)
        if not (
            (self.settings.llm_provider == "gemini" and self.settings.gemini_api_key)
            or (self.settings.llm_provider == "openai" and self.settings.openai_api_key)
            or self.settings.llm_provider == "ollama"
        ):
            model_used = getattr(self.llm, "model", "mock") if self.settings.llm_provider != "mock" else "mock"

        prompt_text = f"{SYSTEM_PROMPT}\n\n{request.query}\n\n{_build_context_block(chunks)}"
        response = await asyncio.to_thread(
            self._finalize_response,
            request,
            chunks,
            answer,
            model_used,
            _estimate_tokens(prompt_text),
            _estimate_tokens(answer),
            lat,
            query_vector,
            cache_filters,
            condensed_query,
            expanded_query,
        )
        yield {"event": "done", "data": response.model_dump()}

    def corpus_summary(self) -> list[dict[str, object]]:
        """Summarize indexed documents, chunk counts, and metadata."""
        by_doc: dict[str, dict[str, object]] = {}
        chunk_counts: dict[str, int] = {}
        for chunk in self.bm25.chunks or self.vector_store.list_chunks():
            chunk_counts[chunk.doc_id] = chunk_counts.get(chunk.doc_id, 0) + 1
            if chunk.doc_id not in by_doc:
                by_doc[chunk.doc_id] = {
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "source": chunk.source,
                    "chunks": 1,
                    "metadata": dict(chunk.metadata),
                }
            else:
                by_doc[chunk.doc_id]["chunks"] = chunk_counts[chunk.doc_id]
        return sorted(by_doc.values(), key=lambda x: str(x["doc_id"]))
