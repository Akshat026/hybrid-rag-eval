"""Vector store abstraction backed by Qdrant (embedded or remote) or In-Memory NumPy."""

from __future__ import annotations

import uuid
import zlib
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from hybrid_rag.models import Chunk

_TOP_LEVEL_CHUNK_FIELDS = frozenset({"chunk_id", "doc_id", "title", "source", "section"})


def _chunk_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def chunk_matches_filters(chunk: Chunk, filters: dict[str, str | list[str]] | None) -> bool:
    """Return True if chunk satisfies all metadata/field filters (exact, list-IN, or __contains)."""
    if not filters:
        return True
    for raw_key, expected in filters.items():
        contains = raw_key.endswith("__contains")
        key = raw_key[: -len("__contains")] if contains else raw_key
        actual = str(getattr(chunk, key, "")) if key in _TOP_LEVEL_CHUNK_FIELDS else str(chunk.metadata.get(key, ""))

        if contains:
            needles = expected if isinstance(expected, list) else [expected]
            if not any(str(n).lower() in actual.lower() for n in needles):
                return False
        elif isinstance(expected, list):
            if actual not in {str(x) for x in expected}:
                return False
        elif actual != str(expected):
            return False
    return True


def _text_to_sparse_vector(text: str) -> qm.SparseVector:
    from hybrid_rag.retrieval.sparse import tokenize_technical

    tokens = tokenize_technical(text)
    if not tokens:
        return qm.SparseVector(indices=[], values=[])
    counts: Counter[int] = Counter()
    for tok in tokens:
        idx = zlib.crc32(tok.encode("utf-8")) % 65536
        counts[idx] += 1
    indices = sorted(counts.keys())
    values = [float(counts[i]) for i in indices]
    return qm.SparseVector(indices=indices, values=values)


class VectorStore(ABC):
    """Abstract vector store interface for dense retrieval."""

    @abstractmethod
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Insert or update chunks with their dense embeddings."""

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        filters: dict[str, str | list[str]] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return top_k (Chunk, cosine_similarity) pairs."""

    @abstractmethod
    def count(self) -> int:
        """Return number of indexed vectors."""

    @abstractmethod
    def list_chunks(self) -> list[Chunk]:
        """Return all stored chunks."""

    @abstractmethod
    def clear(self) -> None:
        """Delete all stored chunks."""

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all chunks belonging to doc_id and return removed count."""


class InMemoryVectorStore(VectorStore):
    """Lightweight NumPy cosine-similarity vector store."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._cached_ids: list[str] | None = None
        self._cached_matrix: np.ndarray | None = None

    def _invalidate_cache(self) -> None:
        self._cached_ids = None
        self._cached_matrix = None

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for chunk, vec in zip(chunks, embeddings, strict=True):
            self._chunks[chunk.chunk_id] = chunk
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            self._vectors[chunk.chunk_id] = arr / norm if norm > 0 else arr
        self._invalidate_cache()

    def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        filters: dict[str, str | list[str]] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm

        if not filters:
            if self._cached_matrix is None or self._cached_ids is None:
                self._cached_ids = list(self._chunks.keys())
                self._cached_matrix = np.stack([self._vectors[cid] for cid in self._cached_ids])
            ids = self._cached_ids
            mat = self._cached_matrix
        else:
            ids = [cid for cid, chunk in self._chunks.items() if chunk_matches_filters(chunk, filters)]
            if not ids:
                return []
            mat = np.stack([self._vectors[cid] for cid in ids])

        scores = mat @ q
        n_top = min(top_k, len(scores))
        if len(scores) > n_top * 4:
            # argpartition is O(N) instead of O(N log N) for 5k-50k chunks
            part_idx = np.argpartition(-scores, n_top - 1)[:n_top]
            top_idx = part_idx[np.argsort(-scores[part_idx])]
        else:
            top_idx = np.argsort(-scores)[:n_top]
        return [(self._chunks[ids[i]], float(scores[i])) for i in top_idx]

    def count(self) -> int:
        return len(self._chunks)

    def list_chunks(self) -> list[Chunk]:
        return list(self._chunks.values())

    def clear(self) -> None:
        self._chunks.clear()
        self._vectors.clear()
        self._invalidate_cache()

    def delete_by_doc_id(self, doc_id: str) -> int:
        to_remove = [cid for cid, chunk in self._chunks.items() if chunk.doc_id == doc_id]
        for cid in to_remove:
            self._chunks.pop(cid, None)
            self._vectors.pop(cid, None)
        if to_remove:
            self._invalidate_cache()
        return len(to_remove)


class QdrantVectorStore(VectorStore):
    """Qdrant vector store supporting local embedded persistence or remote Qdrant server."""

    def __init__(
        self,
        collection_name: str,
        vector_size: int,
        path: str | None = None,
        url: str | None = None,
        api_key: str | None = None,
        enable_sparse: bool = False,
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.enable_sparse = enable_sparse

        if url:
            self.client = QdrantClient(url=url, api_key=api_key)
        elif path == ":memory:" or path is None:
            self.client = QdrantClient(":memory:")
        else:
            Path(path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=path)

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            if self.enable_sparse:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        "dense": qm.VectorParams(size=self.vector_size, distance=qm.Distance.COSINE)
                    },
                    sparse_vectors_config={"sparse": qm.SparseVectorParams()},
                )
            else:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=qm.VectorParams(
                        size=self.vector_size,
                        distance=qm.Distance.COSINE,
                    ),
                )

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]], batch_size: int = 256) -> None:
        if not chunks:
            return
        points: list[qm.PointStruct] = []
        for chunk, vec in zip(chunks, embeddings, strict=True):
            vector_data: qm.VectorStruct
            if self.enable_sparse:
                sparse_vec = _text_to_sparse_vector(f"{chunk.title} {chunk.section} {chunk.text}")
                vector_data = {"dense": vec, "sparse": sparse_vec}
            else:
                vector_data = vec
            points.append(
                qm.PointStruct(
                    id=_chunk_uuid(chunk.chunk_id),
                    vector=vector_data,
                    payload=chunk.model_dump(),
                )
            )
            if len(points) >= batch_size:
                self.client.upsert(collection_name=self.collection_name, points=points)
                points.clear()
        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)

    def _build_qdrant_filter(self, filters: dict[str, str | list[str]] | None) -> qm.Filter | None:
        if not filters:
            return None
        conditions: list[qm.Condition] = []
        for raw_key, expected in filters.items():
            contains = raw_key.endswith("__contains")
            key = raw_key[: -len("__contains")] if contains else raw_key
            field = key if key in _TOP_LEVEL_CHUNK_FIELDS else f"metadata.{key}"
            if contains:
                val = expected[0] if isinstance(expected, list) else expected
                conditions.append(qm.FieldCondition(key=field, match=qm.MatchText(text=str(val))))
            elif isinstance(expected, list):
                conditions.append(qm.FieldCondition(key=field, match=qm.MatchAny(any=[str(x) for x in expected])))
            else:
                conditions.append(qm.FieldCondition(key=field, match=qm.MatchValue(value=str(expected))))
        return qm.Filter(must=conditions)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        filters: dict[str, str | list[str]] | None = None,
    ) -> list[tuple[Chunk, float]]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using="dense" if self.enable_sparse else None,
            query_filter=self._build_qdrant_filter(filters),
            limit=top_k,
            with_payload=True,
        )
        results: list[tuple[Chunk, float]] = []
        for point in response.points:
            if point.payload:
                results.append((Chunk.model_validate(point.payload), float(point.score)))
        return results

    def hybrid_search(
        self,
        query_vector: list[float],
        query_text: str,
        top_k: int = 20,
        filters: dict[str, str | list[str]] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Run native Qdrant dense + sparse RRF fusion when enable_sparse=True."""
        if not self.enable_sparse:
            return self.search(query_vector, top_k=top_k, filters=filters)
        q_filter = self._build_qdrant_filter(filters)
        sparse_q = _text_to_sparse_vector(query_text)
        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                qm.Prefetch(query=query_vector, using="dense", filter=q_filter, limit=top_k * 2),
                qm.Prefetch(query=sparse_q, using="sparse", filter=q_filter, limit=top_k * 2),
            ],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        results: list[tuple[Chunk, float]] = []
        for point in response.points:
            if point.payload:
                results.append((Chunk.model_validate(point.payload), float(point.score)))
        return results

    def count(self) -> int:
        info = self.client.get_collection(self.collection_name)
        return int(info.points_count or 0)

    def list_chunks(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        offset = None
        while True:
            records, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for rec in records:
                if rec.payload:
                    chunks.append(Chunk.model_validate(rec.payload))
            if next_offset is None:
                break
            offset = next_offset
        return chunks

    def clear(self) -> None:
        self.client.delete_collection(collection_name=self.collection_name)
        self._ensure_collection()

    def delete_by_doc_id(self, doc_id: str) -> int:
        doc_filter = qm.Filter(
            must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))]
        )
        removed = int(self.client.count(collection_name=self.collection_name, count_filter=doc_filter).count or 0)
        if removed:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=qm.FilterSelector(filter=doc_filter),
            )
        return removed
