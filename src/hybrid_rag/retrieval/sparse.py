"""Sparse BM25 and SQLite FTS5 retrievers with technical-token-preserving tokenization."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from hybrid_rag.models import Chunk
from hybrid_rag.retrieval.vector_store import chunk_matches_filters

# Matches alphanumeric tokens including internal :, -, _, . (e.g. ndots:5, SQLSTATE, 40P01, 502)
_COMPOUND_RE = re.compile(r"[a-zA-Z0-9]+(?:[:._-][a-zA-Z0-9]+)*")
_SUBTOKEN_RE = re.compile(r"[a-zA-Z0-9]+")

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with",
})


def tokenize_technical(text: str) -> list[str]:
    """Tokenize technical prose preserving compound codes plus their split subtokens."""
    lowered = text.lower()
    tokens: list[str] = []
    for match in _COMPOUND_RE.finditer(lowered):
        compound = match.group(0)
        if compound not in _STOPWORDS:
            tokens.append(compound)
        # Also emit sub-parts if compound contains separators (e.g. exit-137 -> exit, 137)
        if any(sep in compound for sep in (":", ".", "_", "-")):
            for sub in _SUBTOKEN_RE.findall(compound):
                if sub not in _STOPWORDS and sub != compound:
                    tokens.append(sub)
    return tokens


class BM25Retriever:
    """In-memory BM25Okapi sparse index with optional disk persistence."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def index_chunks(self, chunks: list[Chunk]) -> None:
        """Replace the BM25 index with the given chunks."""
        self._chunks = list(chunks)
        self._tokenized_corpus = [tokenize_technical(f"{c.title} {c.section} {c.text}") for c in self._chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

    def upsert_chunks(self, new_chunks: list[Chunk]) -> None:
        """Add or replace chunks by chunk_id and rebuild the BM25 statistics."""
        by_id = {c.chunk_id: c for c in self._chunks}
        for chunk in new_chunks:
            by_id[chunk.chunk_id] = chunk
        self.index_chunks(list(by_id.values()))

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Remove all chunks belonging to a document ID."""
        remaining = [c for c in self._chunks if c.doc_id != doc_id]
        removed = len(self._chunks) - len(remaining)
        if removed:
            self.index_chunks(remaining)
        return removed

    def search(
        self,
        query: str,
        top_k: int = 20,
        filters: dict[str, str | list[str]] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return top_k (Chunk, bm25_score) pairs sorted descending."""
        if not self._bm25 or not self._chunks:
            return []
        q_tokens = tokenize_technical(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        if not filters:
            n_top = min(top_k, len(scores))
            if len(scores) > n_top * 4:
                part_idx = np.argpartition(-scores, n_top - 1)[:n_top]
                ranked_indices = part_idx[np.argsort(-scores[part_idx])].tolist()
            else:
                ranked_indices = np.argsort(-scores)[:n_top].tolist()
        else:
            candidate_indices = [i for i, chunk in enumerate(self._chunks) if chunk_matches_filters(chunk, filters)]
            ranked_indices = sorted(candidate_indices, key=lambda i: float(scores[i]), reverse=True)[:top_k]
        return [(self._chunks[i], float(scores[i])) for i in ranked_indices if float(scores[i]) > 0.0]

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"chunks": [c.model_dump() for c in self._chunks]}
        target.write_text(json.dumps(payload), encoding="utf-8")

    def load(self, path: str | Path) -> bool:
        target = Path(path)
        if not target.exists():
            return False
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False
        chunks = [Chunk.model_validate(item) for item in data.get("chunks", [])]
        self.index_chunks(chunks)
        return True


class SQLiteFTS5Retriever:
    """Disk- or memory-backed SQLite FTS5 sparse retriever using technical tokenization."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()
        self._chunks: list[Chunk] = self._load_all_chunks()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fts_chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                chunk_json TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS fts_index USING fts5(
                chunk_id UNINDEXED,
                tokens
            )
            """
        )
        self._conn.commit()

    def _load_all_chunks(self) -> list[Chunk]:
        rows = self._conn.execute("SELECT chunk_json FROM fts_chunks ORDER BY rowid").fetchall()
        return [Chunk.model_validate_json(row[0]) for row in rows]

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def _tokens_text(self, chunk: Chunk) -> str:
        return " ".join(tokenize_technical(f"{chunk.title} {chunk.section} {chunk.text}"))

    def index_chunks(self, chunks: list[Chunk]) -> None:
        """Replace the FTS5 index with the given chunks."""
        self._conn.execute("DELETE FROM fts_chunks")
        self._conn.execute("DELETE FROM fts_index")
        if chunks:
            self._conn.executemany(
                "INSERT INTO fts_chunks (chunk_id, doc_id, chunk_json) VALUES (?, ?, ?)",
                [(c.chunk_id, c.doc_id, c.model_dump_json()) for c in chunks],
            )
            self._conn.executemany(
                "INSERT INTO fts_index (chunk_id, tokens) VALUES (?, ?)",
                [(c.chunk_id, self._tokens_text(c)) for c in chunks],
            )
        self._conn.commit()
        self._chunks = list(chunks)

    def upsert_chunks(self, new_chunks: list[Chunk]) -> None:
        """Insert or update chunks cleanly in FTS5."""
        if not new_chunks:
            return
        for chunk in new_chunks:
            self._conn.execute("DELETE FROM fts_index WHERE chunk_id = ?", (chunk.chunk_id,))
            self._conn.execute(
                "INSERT OR REPLACE INTO fts_chunks (chunk_id, doc_id, chunk_json) VALUES (?, ?, ?)",
                (chunk.chunk_id, chunk.doc_id, chunk.model_dump_json()),
            )
            self._conn.execute(
                "INSERT INTO fts_index (chunk_id, tokens) VALUES (?, ?)",
                (chunk.chunk_id, self._tokens_text(chunk)),
            )
        self._conn.commit()
        self._chunks = self._load_all_chunks()

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Remove all chunks belonging to a document ID."""
        rows = self._conn.execute("SELECT chunk_id FROM fts_chunks WHERE doc_id = ?", (doc_id,)).fetchall()
        if not rows:
            return 0
        cids = [(r[0],) for r in rows]
        self._conn.executemany("DELETE FROM fts_index WHERE chunk_id = ?", cids)
        self._conn.execute("DELETE FROM fts_chunks WHERE doc_id = ?", (doc_id,))
        self._conn.commit()
        self._chunks = self._load_all_chunks()
        return len(rows)

    def search(
        self,
        query: str,
        top_k: int = 20,
        filters: dict[str, str | list[str]] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return top_k (Chunk, bm25_score) pairs using SQLite FTS5 bm25()."""
        q_tokens = tokenize_technical(query)
        if not q_tokens or not self._chunks:
            return []

        unique_tokens = list(dict.fromkeys(q_tokens))
        match_expr = " OR ".join('"' + tok.replace('"', '""') + '"' for tok in unique_tokens)
        fetch_limit = top_k * 5 if filters else top_k

        rows = self._conn.execute(
            """
            SELECT c.chunk_json, -bm25(fts_index) AS score
            FROM fts_index
            JOIN fts_chunks c ON c.chunk_id = fts_index.chunk_id
            WHERE fts_index MATCH ?
            ORDER BY score DESC
            LIMIT ?
            """,
            (match_expr, fetch_limit),
        ).fetchall()

        results: list[tuple[Chunk, float]] = []
        for chunk_json, score in rows:
            chunk = Chunk.model_validate_json(chunk_json)
            if chunk_matches_filters(chunk, filters):
                results.append((chunk, max(0.0, float(score))))
                if len(results) >= top_k:
                    break
        return results

    def save(self, path: str | Path) -> None:
        return None

    def load(self, path: str | Path) -> bool:
        self._chunks = self._load_all_chunks()
        return bool(self._chunks)

    def close(self) -> None:
        self._conn.close()


def build_sparse_retriever(backend: str = "bm25", fts5_db_path: str | Path = ":memory:") -> BM25Retriever | SQLiteFTS5Retriever:
    """Factory returning the configured sparse retriever backend."""
    if backend == "bm25":
        return BM25Retriever()
    if backend == "fts5":
        return SQLiteFTS5Retriever(db_path=fts5_db_path)
    raise ValueError(f"Unsupported sparse backend: {backend}")
