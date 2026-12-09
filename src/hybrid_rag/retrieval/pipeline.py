"""End-to-end Hybrid RAG pipeline orchestrating caching, retrieval, RRF, reranking, and generation."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

from hybrid_rag.cache import QdrantSemanticCache, SemanticCache
from hybrid_rag.config import Settings, estimate_cost_usd
from hybrid_rag.generation import LLMProvider, build_llm_provider
from hybrid_rag.generation.llm import SYSTEM_PROMPT, _build_context_block, _estimate_tokens
from hybrid_rag.ingestion import chunk_documents, load_corpus_directory
from hybrid_rag.ingestion.sanitizer import inspect_and_sanitize_text
from hybrid_rag.models import (
    Chunk,
    Document,
    QueryRequest,
    QueryResponse,
    RetrievalStrategy,
    RetrievedChunk,
    StageLatency,
)
from hybrid_rag.observability import build_request_spans
from hybrid_rag.retrieval.embeddings import Embedder, build_embedder
from hybrid_rag.retrieval.fusion import deduplicate_and_mmr, reciprocal_rank_fusion
from hybrid_rag.retrieval.query_rewriter import (
    condense_follow_up_query,
    expand_technical_query,
    generate_hypothetical_passage,
    generate_multi_queries,
    infer_metadata_filters,
)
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
        self._doc_hashes: dict[str, str] = {}
        self.last_ingest_stats: dict[str, int | list[str]] = {
            "skipped_unchanged": 0,
            "sanitized_docs": 0,
            "injection_flagged_docs": [],
        }
        if self.settings.vector_store_backend == "qdrant" and self.settings.qdrant_path != ":memory:":
            self._load_doc_hashes()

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

    def _compute_doc_hash(self, doc: Document) -> str:
        meta_blob = json.dumps(sorted(doc.metadata.items()), separators=(",", ":"))
        raw = (
            f"{doc.doc_id}\n{doc.title}\n{doc.content}\n{meta_blob}\n"
            f"{self.settings.chunk_size}:{self.settings.chunk_overlap}:{self.settings.chunk_unit}:{self.settings.embedding_model}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _load_doc_hashes(self) -> None:
        hash_path = Path(self.settings.doc_hashes_path)
        if hash_path.exists():
            try:
                data = json.loads(hash_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._doc_hashes = {str(k): str(v) for k, v in data.items()}
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._doc_hashes = {}

    def _save_doc_hashes(self) -> None:
        if self.settings.vector_store_backend == "qdrant" and self.settings.qdrant_path != ":memory:":
            hash_path = Path(self.settings.doc_hashes_path)
            hash_path.parent.mkdir(parents=True, exist_ok=True)
            hash_path.write_text(json.dumps(self._doc_hashes, indent=2), encoding="utf-8")

    def ingest_documents(self, docs: list[Document], rebuild: bool = False, incremental: bool = False) -> int:
        """Sanitize, deduplicate by content hash (if incremental), chunk, embed, and index documents."""
        sanitized_docs: list[Document] = []
        flagged_docs: list[str] = []
        sanitized_count = 0

        for doc in docs:
            if self.settings.sanitize_ingested_docs:
                res = inspect_and_sanitize_text(doc.content)
                if res.injection_detected:
                    meta = dict(doc.metadata)
                    meta["injection_detected"] = "true"
                    meta["injection_flags"] = ",".join(res.flags)
                    doc = doc.model_copy(update={"content": res.sanitized_text, "metadata": meta})
                    sanitized_count += 1
                    flagged_docs.append(doc.doc_id)
            sanitized_docs.append(doc)

        if rebuild:
            self._doc_hashes.clear()
            self.vector_store.clear()
            self.bm25.index_chunks([])
            target_docs = sanitized_docs
            skipped_unchanged = 0
        elif incremental:
            target_docs = []
            skipped_unchanged = 0
            for doc in sanitized_docs:
                new_hash = self._compute_doc_hash(doc)
                if self._doc_hashes.get(doc.doc_id) == new_hash:
                    skipped_unchanged += 1
                    continue
                target_docs.append(doc)
        else:
            target_docs = sanitized_docs
            skipped_unchanged = 0

        self.last_ingest_stats = {
            "skipped_unchanged": skipped_unchanged,
            "sanitized_docs": sanitized_count,
            "injection_flagged_docs": flagged_docs,
        }

        if not target_docs:
            return 0

        if not rebuild:
            for doc_id in {doc.doc_id for doc in target_docs}:
                self.vector_store.delete_by_doc_id(doc_id)
                self.bm25.delete_by_doc_id(doc_id)

        chunks: list[Chunk] = chunk_documents(
            target_docs,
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

        for doc in target_docs:
            self._doc_hashes[doc.doc_id] = self._compute_doc_hash(doc)
        self._save_doc_hashes()

        if self.settings.vector_store_backend == "qdrant" and self.settings.qdrant_path != ":memory:":
            self.bm25.save(self.settings.bm25_index_path)

        if self.cache is not None:
            if rebuild or not hasattr(self.cache, "invalidate_by_doc_id"):
                self.cache.clear()
            elif isinstance(self.cache, SemanticCache):
                for doc in target_docs:
                    self.cache.invalidate_by_doc_id(doc.doc_id, include_empty=True)
            else:
                for doc in target_docs:
                    self.cache.invalidate_by_doc_id(doc.doc_id)
        self._section_index: dict[tuple[str, str], list[Chunk]] | None = None
        return len(chunks)

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks for doc_id from both vector store and BM25, and invalidate cache."""
        vec_removed = self.vector_store.delete_by_doc_id(doc_id)
        bm25_removed = self.bm25.delete_by_doc_id(doc_id)
        removed = max(vec_removed, bm25_removed)
        self._doc_hashes.pop(doc_id, None)
        if removed:
            self._save_doc_hashes()
            if self.settings.vector_store_backend == "qdrant" and self.settings.qdrant_path != ":memory:":
                self.bm25.save(self.settings.bm25_index_path)
            if self.cache is not None:
                if hasattr(self.cache, "invalidate_by_doc_id"):
                    self.cache.invalidate_by_doc_id(doc_id)
                else:
                    self.cache.clear()
            self._section_index = None
        return removed

    def _get_section_index(self) -> dict[tuple[str, str], list[Chunk]]:
        cached = getattr(self, "_section_index", None)
        if cached is not None:
            return cached
        all_chunks = self.bm25.chunks or self.vector_store.list_chunks()
        grouped: dict[tuple[str, str], list[Chunk]] = {}
        for ch in all_chunks:
            grouped.setdefault((ch.doc_id, ch.section), []).append(ch)
        for items in grouped.values():
            items.sort(key=lambda c: c.chunk_index)
        self._section_index = grouped
        return grouped

    def _expand_parent_sections(self, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Small-to-big expansion merging sibling chunks belonging to each hit's section."""
        sec_idx = self._get_section_index()
        expanded: list[RetrievedChunk] = []
        seen_sections: set[tuple[str, str]] = set()
        max_chars = self.settings.parent_max_chars

        for rc in candidates:
            key = (rc.chunk.doc_id, rc.chunk.section)
            if key in seen_sections:
                continue
            seen_sections.add(key)
            siblings = sec_idx.get(key) or [rc.chunk]
            combined = rc.chunk.text
            if len(siblings) > 1:
                parts: list[str] = []
                total = 0
                for sib in siblings:
                    if total + len(sib.text) > max_chars and parts:
                        break
                    parts.append(sib.text)
                    total += len(sib.text)
                combined = "\n\n".join(parts)
            parent_chunk = rc.chunk.model_copy(update={"text": combined})
            expanded.append(rc.model_copy(update={"chunk": parent_chunk}))
            if len(expanded) >= top_k:
                break
        return expanded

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

        if strategy == "hybrid_hyde_rerank":
            hyde_text = generate_hypothetical_passage(query, llm=self.llm)
            t0 = time.perf_counter()
            hyde_vec = self.embedder.embed_query(hyde_text)
            lat.embed_query_ms = round((time.perf_counter() - t0) * 1000, 3)

            t0 = time.perf_counter()
            dense_results = self.vector_store.search(hyde_vec, top_k=cand_k, filters=filters)
            lat.dense_search_ms = round((time.perf_counter() - t0) * 1000, 3)

            t0 = time.perf_counter()
            sparse_results = self.bm25.search(query, top_k=cand_k, filters=filters)
            lat.sparse_search_ms = round((time.perf_counter() - t0) * 1000, 3)

            t0 = time.perf_counter()
            fused = reciprocal_rank_fusion(
                dense_results=dense_results,
                sparse_results=sparse_results,
                top_k=cand_k,
                rrf_k=self.settings.rrf_k,
                dense_weight=self.settings.dense_weight,
                sparse_weight=self.settings.sparse_weight,
            )
            lat.fusion_ms = round((time.perf_counter() - t0) * 1000, 3)

            t0 = time.perf_counter()
            reranked = self.reranker.rerank(query, fused, top_k=k)
            lat.rerank_ms = round((time.perf_counter() - t0) * 1000, 3)
            return reranked, lat

        if strategy == "hybrid_multiquery_rerank":
            variants = generate_multi_queries(query, max_variants=3)
            t0 = time.perf_counter()
            q_vecs = [query_vector] if (query_vector is not None and variants) else []
            for v in variants[len(q_vecs) :]:
                q_vecs.append(self.embedder.embed_query(v))
            lat.embed_query_ms = round((time.perf_counter() - t0) * 1000, 3)

            t0 = time.perf_counter()
            dense_best: dict[str, tuple[Chunk, float]] = {}
            for qv in q_vecs:
                for ch, sc in self.vector_store.search(qv, top_k=cand_k, filters=filters):
                    if ch.chunk_id not in dense_best or sc > dense_best[ch.chunk_id][1]:
                        dense_best[ch.chunk_id] = (ch, sc)
            dense_results = sorted(dense_best.values(), key=lambda x: x[1], reverse=True)[:cand_k]
            lat.dense_search_ms = round((time.perf_counter() - t0) * 1000, 3)

            t0 = time.perf_counter()
            sparse_best: dict[str, tuple[Chunk, float]] = {}
            for v in variants:
                for ch, sc in self.bm25.search(v, top_k=cand_k, filters=filters):
                    if ch.chunk_id not in sparse_best or sc > sparse_best[ch.chunk_id][1]:
                        sparse_best[ch.chunk_id] = (ch, sc)
            sparse_results = sorted(sparse_best.values(), key=lambda x: x[1], reverse=True)[:cand_k]
            lat.sparse_search_ms = round((time.perf_counter() - t0) * 1000, 3)

            t0 = time.perf_counter()
            fused = reciprocal_rank_fusion(
                dense_results=dense_results,
                sparse_results=sparse_results,
                top_k=cand_k,
                rrf_k=self.settings.rrf_k,
                dense_weight=self.settings.dense_weight,
                sparse_weight=self.settings.sparse_weight,
            )
            lat.fusion_ms = round((time.perf_counter() - t0) * 1000, 3)

            t0 = time.perf_counter()
            reranked = self.reranker.rerank(query, fused, top_k=k)
            lat.rerank_ms = round((time.perf_counter() - t0) * 1000, 3)
            return reranked, lat

        should_expand = self.settings.query_expansion_enabled if expand_query is None else expand_query
        retrieval_query = expand_technical_query(query) if should_expand else query

        retrieval_vector = query_vector
        if strategy != "sparse_only" and (retrieval_vector is None or retrieval_query != query):
            t0 = time.perf_counter()
            retrieval_vector = self.embedder.embed_query(retrieval_query)
            lat.embed_query_ms = round((time.perf_counter() - t0) * 1000, 3)

        effective_filters = filters
        if strategy == "hybrid_metadata_routed" and effective_filters is None:
            effective_filters = infer_metadata_filters(query)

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
                filters=effective_filters,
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

        dense_results = []
        sparse_results = []
        search_k = cand_k * 2 if strategy == "hybrid_mmr_rerank" else cand_k

        if strategy != "sparse_only":
            t0 = time.perf_counter()
            dense_results = self.vector_store.search(retrieval_vector or [], top_k=search_k, filters=effective_filters)
            lat.dense_search_ms = round((time.perf_counter() - t0) * 1000, 3)

        if strategy != "dense_only":
            t0 = time.perf_counter()
            sparse_results = self.bm25.search(retrieval_query, top_k=search_k, filters=effective_filters)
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
            top_k=cand_k * 2 if strategy == "hybrid_mmr_rerank" else cand_k,
            rrf_k=self.settings.rrf_k,
            dense_weight=self.settings.dense_weight,
            sparse_weight=self.settings.sparse_weight,
        )
        # Safety backfill if metadata routing over-constrained a cross-cutting query
        if strategy == "hybrid_metadata_routed" and effective_filters and filters is None and len(fused) < k:
            unfiltered_d = self.vector_store.search(retrieval_vector or [], top_k=cand_k, filters=None)
            unfiltered_s = self.bm25.search(retrieval_query, top_k=cand_k, filters=None)
            fallback_fused = reciprocal_rank_fusion(
                dense_results=unfiltered_d,
                sparse_results=unfiltered_s,
                top_k=cand_k,
                rrf_k=self.settings.rrf_k,
                dense_weight=self.settings.dense_weight,
                sparse_weight=self.settings.sparse_weight,
            )
            seen_ids = {c.chunk.chunk_id for c in fused}
            for item in fallback_fused:
                if item.chunk.chunk_id not in seen_ids:
                    fused.append(item)
                    seen_ids.add(item.chunk.chunk_id)
        lat.fusion_ms = round((time.perf_counter() - t0) * 1000, 3)

        if strategy == "hybrid_rrf":
            return fused[:k], lat

        if strategy == "hybrid_mmr_rerank":
            fused = deduplicate_and_mmr(
                candidates=fused,
                query_vector=retrieval_vector or self.embedder.embed_query(retrieval_query),
                embedder=self.embedder,
                top_k=cand_k,
                lambda_mult=self.settings.mmr_lambda,
                dedup_threshold=self.settings.mmr_dedup_threshold,
            )

        t0 = time.perf_counter()
        rerank_target = cand_k if strategy == "hybrid_parent_doc" else k
        reranked = self.reranker.rerank(query, fused, top_k=rerank_target)
        lat.rerank_ms = round((time.perf_counter() - t0) * 1000, 3)

        if strategy == "hybrid_parent_doc":
            return self._expand_parent_sections(reranked, top_k=k), lat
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
                        "trace_id": None,
                        "spans": [],
                    }
                )
                tr_id, tr_spans = build_request_spans(ready)
                ready = ready.model_copy(update={"trace_id": tr_id, "spans": tr_spans})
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
            tr_id, tr_spans = build_request_spans(refusal)
            refusal = refusal.model_copy(update={"trace_id": tr_id, "spans": tr_spans})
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

        unentailed_citations: list[str] = []
        entailment_rate: float | None = None
        if self.settings.entailment_check_enabled and citations:
            from hybrid_rag.evaluation.entailment import build_entailment_scorer, verify_citation_entailment

            scorer = build_entailment_scorer(
                backend=self.settings.entailment_backend,
                model_name=self.settings.entailment_nli_model,
            )
            _, unentailed_citations, entailment_rate, _ = verify_citation_entailment(
                answer=answer,
                chunks=chunks,
                scorer=scorer,
                threshold=self.settings.entailment_threshold,
            )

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
            unentailed_citations=unentailed_citations,
            citation_entailment_rate=entailment_rate,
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
        tr_id, tr_spans = build_request_spans(response)
        response = response.model_copy(update={"trace_id": tr_id, "spans": tr_spans})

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
