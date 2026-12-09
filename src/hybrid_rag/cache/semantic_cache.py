"""SQLite-backed semantic query cache using cosine similarity over query embeddings."""

from __future__ import annotations

import json
import sqlite3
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

    def _filters_key(self, filters: dict[str, str] | None) -> str:
        if not filters:
            return ""
        return json.dumps({str(k): str(v) for k, v in sorted(filters.items())}, separators=(",", ":"))

    def lookup(
        self,
        query_vector: list[float],
        strategy: RetrievalStrategy,
        top_k: int,
        namespace: str | None = None,
        filters: dict[str, str] | None = None,
    ) -> tuple[QueryResponse, float] | None:
        """Return cached QueryResponse and similarity score if >= threshold."""
        self._prune_expired()
        ns = namespace or self.namespace
        f_key = self._filters_key(filters)
        rows = self._conn.execute(
            "SELECT embedding_json, response_json FROM semantic_cache WHERE namespace = ? AND strategy = ? AND top_k = ? AND filters_key = ?",
            (ns, strategy, top_k, f_key),
        ).fetchall()

        if not rows:
            self._misses += 1
            return None

        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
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
            self._hits += 1
            cached = QueryResponse.model_validate_json(best_payload)
            return cached, round(best_sim, 4)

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
        filters: dict[str, str] | None = None,
    ) -> None:
        """Persist a query embedding and its response."""
        self._prune_expired()
        ns = namespace or self.namespace
        f_key = self._filters_key(filters)
        self._conn.execute(
            """
            INSERT INTO semantic_cache (namespace, filters_key, query, strategy, top_k, embedding_json, response_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ns,
                f_key,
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

    def clear(self) -> int:
        """Remove all cached entries and return deleted count."""
        cur = self._conn.execute("DELETE FROM semantic_cache")
        self._conn.commit()
        self._hits = 0
        self._misses = 0
        return int(cur.rowcount or 0)

    def stats(self) -> dict[str, int | float | str]:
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
        self._conn.close()
