"""Vector store abstraction backed by Qdrant (embedded or remote) or In-Memory NumPy."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from hybrid_rag.models import Chunk

_TOP_LEVEL_CHUNK_FIELDS = frozenset({"chunk_id", "doc_id", "title", "source", "section"})


def _chunk_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def chunk_matches_filters(chunk: Chunk, filters: dict[str, str] | None) -> bool:
    """Return True if chunk satisfies all exact-match metadata/field filters."""
    if not filters:
        return True
    for key, expected in filters.items():
        if key in _TOP_LEVEL_CHUNK_FIELDS:
            if str(getattr(chunk, key, "")) != str(expected):
                return False
        elif chunk.metadata.get(key) != str(expected):
            return False
    return True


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
        filters: dict[str, str] | None = None,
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

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for chunk, vec in zip(chunks, embeddings, strict=True):
            self._chunks[chunk.chunk_id] = chunk
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            self._vectors[chunk.chunk_id] = arr / norm if norm > 0 else arr

    def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        filters: dict[str, str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        ids = [cid for cid, chunk in self._chunks.items() if chunk_matches_filters(chunk, filters)]
        if not ids:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm

        mat = np.stack([self._vectors[cid] for cid in ids])
        scores = mat @ q
        top_idx = np.argsort(-scores)[:top_k]
        return [(self._chunks[ids[i]], float(scores[i])) for i in top_idx]

    def count(self) -> int:
        return len(self._chunks)

    def list_chunks(self) -> list[Chunk]:
        return list(self._chunks.values())

    def clear(self) -> None:
        self._chunks.clear()
        self._vectors.clear()

    def delete_by_doc_id(self, doc_id: str) -> int:
        to_remove = [cid for cid, chunk in self._chunks.items() if chunk.doc_id == doc_id]
        for cid in to_remove:
            self._chunks.pop(cid, None)
            self._vectors.pop(cid, None)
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
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size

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
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qm.VectorParams(
                    size=self.vector_size,
                    distance=qm.Distance.COSINE,
                ),
            )

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        points = [
            qm.PointStruct(
                id=_chunk_uuid(chunk.chunk_id),
                vector=vec,
                payload=chunk.model_dump(),
            )
            for chunk, vec in zip(chunks, embeddings, strict=True)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

    def _build_qdrant_filter(self, filters: dict[str, str] | None) -> qm.Filter | None:
        if not filters:
            return None
        conditions = [
            qm.FieldCondition(
                key=k if k in _TOP_LEVEL_CHUNK_FIELDS else f"metadata.{k}",
                match=qm.MatchValue(value=str(v)),
            )
            for k, v in filters.items()
        ]
        return qm.Filter(must=conditions)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        filters: dict[str, str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=self._build_qdrant_filter(filters),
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
