"""Sparse BM25 retriever with technical-token-preserving tokenization."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from hybrid_rag.models import Chunk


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

    def search(self, query: str, top_k: int = 20) -> list[tuple[Chunk, float]]:
        """Return top_k (Chunk, bm25_score) pairs sorted descending."""
        if not self._bm25 or not self._chunks:
            return []
        q_tokens = tokenize_technical(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_k]
        return [(self._chunks[i], float(scores[i])) for i in ranked_indices if float(scores[i]) > 0.0]

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            pickle.dump({"chunks": self._chunks}, fh)

    def load(self, path: str | Path) -> bool:
        target = Path(path)
        if not target.exists():
            return False
        with target.open("rb") as fh:
            data = pickle.load(fh)
        self.index_chunks(data.get("chunks", []))
        return True
