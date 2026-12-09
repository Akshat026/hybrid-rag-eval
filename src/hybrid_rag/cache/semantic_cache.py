"""SQLite-backed semantic query cache using cosine similarity over query embeddings."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from hybrid_rag.models import QueryResponse, RetrievalStrategy


class SemanticCache:
    """Stores query embeddings and serialized QueryResponse objects in SQLite."""

    def __init__(
        self,
        db_path: str | Path,
        similarity_threshold: float = 0.92,
        namespace: str = "default",
        ttl_seconds: int = 86400,
        max_entries: int = 1000,
    ) -> None:
        self.db_path = str(db_path)
        self.similarity_threshold = similarity_threshold
        self.namespace = namespace
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS semantic_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                namespace TEXT NOT NULL DEFAULT 'default',
                filters_key TEXT NOT NULL DEFAULT '',
                doc_ids_json TEXT NOT NULL DEFAULT '[]',
                query TEXT NOT NULL,
                strategy TEXT NOT NULL,
                top_k INTEGER NOT NULL,
                embedding_json TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(semantic_cache)").fetchall()}
        if "namespace" not in cols:
            self._conn.execute("ALTER TABLE semantic_cache ADD COLUMN namespace TEXT NOT NULL DEFAULT 'default'")
        if "filters_key" not in cols:
            self._conn.execute("ALTER TABLE semantic_cache ADD COLUMN filters_key TEXT NOT NULL DEFAULT ''")
        if "doc_ids_json" not in cols:
            self._conn.execute("ALTER TABLE semantic_cache ADD COLUMN doc_ids_json TEXT NOT NULL DEFAULT '[]'")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_cache_lookup ON semantic_cache(namespace, strategy, top_k, filters_key)"
        )
        self._conn.commit()

    def _prune_expired(self) -> int:
        if self.ttl_seconds <= 0:
            return 0
        cutoff = time.time() - self.ttl_seconds
        has_expired = self._conn.execute(
            "SELECT 1 FROM semantic_cache WHERE created_at < ? LIMIT 1",
            (cutoff,),
        ).fetchone()
        if not has_expired:
            return 0
        cur = self._conn.execute("DELETE FROM semantic_cache WHERE created_at < ?", (cutoff,))
        self._conn.commit()
        return int(cur.rowcount or 0)

    def _enforce_max_entries(self) -> int:
        if self.max_entries <= 0:
            return 0
        cur = self._conn.execute(
            """
            DELETE FROM semantic_cache
            WHERE id NOT IN (
                SELECT id FROM semantic_cache ORDER BY id DESC LIMIT ?
            )
            """,
            (self.max_entries,),
        )
        self._conn.commit()
        return int(cur.rowcount or 0)

    def _filters_key(self, filters: dict[str, str | list[str]] | None) -> str:
        if not filters:
            return ""
        normalized = {
            str(k): [str(x) for x in v] if isinstance(v, list) else str(v)
            for k, v in sorted(filters.items())
        }
        return json.dumps(normalized, separators=(",", ":"))

    def lookup(
        self,
        query_vector: list[float],
        strategy: RetrievalStrategy,
        top_k: int,
        namespace: str | None = None,
        filters: dict[str, str | list[str]] | None = None,
    ) -> tuple[QueryResponse, float] | None:
        """Return cached QueryResponse and similarity score if >= threshold."""
        ns = namespace or self.namespace
        f_key = self._filters_key(filters)
        with self._lock:
            self._prune_expired()
            rows = self._conn.execute(
                "SELECT embedding_json, response_json FROM semantic_cache WHERE namespace = ? AND strategy = ? AND top_k = ? AND filters_key = ?",
                (ns, strategy, top_k, f_key),
            ).fetchall()

        if not rows:
            with self._lock:
                self._misses += 1
            return None

        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            with self._lock:
                self._misses += 1
            return None
        q = q / q_norm

        best_sim = -1.0
        best_payload: str | None = None

        for emb_json, resp_json in rows:
            vec = np.asarray(json.loads(emb_json), dtype=np.float32)
            v_norm = float(np.linalg.norm(vec))
            if v_norm == 0.0 or vec.shape != q.shape:
                continue
            sim = float(np.dot(q, vec / v_norm))
            if sim > best_sim:
                best_sim = sim
                best_payload = resp_json

        if best_payload is not None and best_sim >= self.similarity_threshold:
            with self._lock:
                self._hits += 1
            cached = QueryResponse.model_validate_json(best_payload)
            return cached, round(best_sim, 4)

        with self._lock:
            self._misses += 1
        return None

    def store(
        self,
        query: str,
        query_vector: list[float],
        strategy: RetrievalStrategy,
        top_k: int,
        response: QueryResponse,
        namespace: str | None = None,
        filters: dict[str, str | list[str]] | None = None,
    ) -> None:
        """Persist a query embedding and its response."""
        ns = namespace or self.namespace
        f_key = self._filters_key(filters)
        doc_ids = sorted({rc.chunk.doc_id for rc in response.retrieved_chunks})
        with self._lock:
            self._prune_expired()
            self._conn.execute(
                """
                INSERT INTO semantic_cache (namespace, filters_key, doc_ids_json, query, strategy, top_k, embedding_json, response_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ns,
                    f_key,
                    json.dumps(doc_ids),
                    query,
                    strategy,
                    top_k,
                    json.dumps(query_vector),
                    response.model_dump_json(),
                    time.time(),
                ),
            )
            self._conn.commit()
            self._enforce_max_entries()

    def invalidate_by_doc_id(self, doc_id: str, include_empty: bool = False) -> int:
        """Delete cached entries whose retrieved chunks reference doc_id."""
        with self._lock:
            rows = self._conn.execute("SELECT id, doc_ids_json, response_json FROM semantic_cache").fetchall()
            to_delete: list[tuple[int,]] = []
            for row_id, doc_ids_json, resp_json in rows:
                try:
                    doc_ids = set(json.loads(doc_ids_json or "[]"))
                except json.JSONDecodeError:
                    doc_ids = set()
                if doc_id in doc_ids or f'"{doc_id}"' in resp_json or (include_empty and not doc_ids):
                    to_delete.append((int(row_id),))
            if not to_delete:
                return 0
            self._conn.executemany("DELETE FROM semantic_cache WHERE id = ?", to_delete)
            self._conn.commit()
            return len(to_delete)

    def clear(self) -> int:
        """Remove all cached entries and return deleted count."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM semantic_cache")
            self._conn.commit()
            self._hits = 0
            self._misses = 0
            return int(cur.rowcount or 0)

    def stats(self) -> dict[str, int | float | str]:
        with self._lock:
            self._prune_expired()
            row = self._conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()
            entries = int(row[0]) if row else 0
            total = self._hits + self._misses
            return {
                "entries": entries,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
                "namespace": self.namespace,
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class QdrantSemanticCache:
    """Qdrant-backed HNSW semantic query cache for O(log N) lookups at scale."""

    def __init__(
        self,
        vector_size: int,
        collection_name: str = "hybrid_rag_cache",
        similarity_threshold: float = 0.92,
        namespace: str = "default",
        ttl_seconds: int = 86400,
        path: str | None = ":memory:",
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        import uuid

        from qdrant_client import QdrantClient
        from qdrant_client.http import models as qm

        self._uuid = uuid
        self._qm = qm
        self.vector_size = vector_size
        self.collection_name = collection_name
        self.similarity_threshold = similarity_threshold
        self.namespace = namespace
        self.ttl_seconds = ttl_seconds
        self._hits = 0
        self._misses = 0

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
                vectors_config=self._qm.VectorParams(
                    size=self.vector_size,
                    distance=self._qm.Distance.COSINE,
                ),
            )

    def _filters_key(self, filters: dict[str, str | list[str]] | None) -> str:
        if not filters:
            return ""
        normalized = {
            str(k): [str(x) for x in v] if isinstance(v, list) else str(v)
            for k, v in sorted(filters.items())
        }
        return json.dumps(normalized, separators=(",", ":"))

    def lookup(
        self,
        query_vector: list[float],
        strategy: RetrievalStrategy,
        top_k: int,
        namespace: str | None = None,
        filters: dict[str, str | list[str]] | None = None,
    ) -> tuple[QueryResponse, float] | None:
        ns = namespace or self.namespace
        f_key = self._filters_key(filters)
        flt = self._qm.Filter(
            must=[
                self._qm.FieldCondition(key="namespace", match=self._qm.MatchValue(value=ns)),
                self._qm.FieldCondition(key="strategy", match=self._qm.MatchValue(value=strategy)),
                self._qm.FieldCondition(key="top_k", match=self._qm.MatchValue(value=top_k)),
                self._qm.FieldCondition(key="filters_key", match=self._qm.MatchValue(value=f_key)),
            ]
        )
        res = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=flt,
            limit=1,
            with_payload=True,
        )
        if not res.points:
            self._misses += 1
            return None
        pt = res.points[0]
        payload = pt.payload or {}
        if self.ttl_seconds > 0 and float(payload.get("created_at", 0.0)) < (time.time() - self.ttl_seconds):
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=self._qm.PointIdsList(points=[pt.id]),
            )
            self._misses += 1
            return None

        sim = float(pt.score)
        if sim >= self.similarity_threshold and "response_json" in payload:
            self._hits += 1
            return QueryResponse.model_validate_json(str(payload["response_json"])), round(sim, 4)

        self._misses += 1
        return None

    def store(
        self,
        query: str,
        query_vector: list[float],
        strategy: RetrievalStrategy,
        top_k: int,
        response: QueryResponse,
        namespace: str | None = None,
        filters: dict[str, str | list[str]] | None = None,
    ) -> None:
        ns = namespace or self.namespace
        f_key = self._filters_key(filters)
        doc_ids = sorted({rc.chunk.doc_id for rc in response.retrieved_chunks})
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                self._qm.PointStruct(
                    id=str(self._uuid.uuid4()),
                    vector=query_vector,
                    payload={
                        "namespace": ns,
                        "filters_key": f_key,
                        "doc_ids": doc_ids,
                        "query": query,
                        "strategy": strategy,
                        "top_k": top_k,
                        "response_json": response.model_dump_json(),
                        "created_at": time.time(),
                    },
                )
            ],
        )

    def invalidate_by_doc_id(self, doc_id: str) -> int:
        """Delete cached points referencing doc_id and return estimated removed count."""
        before = int(self.client.get_collection(self.collection_name).points_count or 0)
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=self._qm.FilterSelector(
                filter=self._qm.Filter(
                    must=[self._qm.FieldCondition(key="doc_ids", match=self._qm.MatchValue(value=doc_id))]
                )
            ),
        )
        after = int(self.client.get_collection(self.collection_name).points_count or 0)
        return max(0, before - after)

    def clear(self) -> int:
        entries = int(self.client.get_collection(self.collection_name).points_count or 0)
        self.client.delete_collection(collection_name=self.collection_name)
        self._ensure_collection()
        self._hits = 0
        self._misses = 0
        return entries

    def stats(self) -> dict[str, int | float | str]:
        entries = int(self.client.get_collection(self.collection_name).points_count or 0)
        total = self._hits + self._misses
        return {
            "entries": entries,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
            "namespace": self.namespace,
            "backend": "qdrant",
        }

    def close(self) -> None:
        self.client.close()
