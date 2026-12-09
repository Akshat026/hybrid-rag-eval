"""Pluggable embedding backends (HuggingFace SentenceTransformers and fast deterministic Hashing)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


class Embedder(ABC):
    """Abstract base class for dense text embedders."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of output vectors."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunks into L2-normalized vectors."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string into an L2-normalized vector."""


class HuggingFaceEmbedder(Embedder):
    """Dense semantic embedder powered by SentenceTransformers."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model = None
        self._dim: int | None = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            if hasattr(self._model, "get_embedding_dimension"):
                self._dim = self._model.get_embedding_dimension()
            else:
                self._dim = self._model.get_sentence_embedding_dimension()
        return self._model

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._get_model()
        return int(self._dim or 384)

    def embed_documents(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        # BGE models benefit from retrieval instruction prefix on queries
        prefix = "Represent this sentence for searching relevant passages: " if "bge" in self.model_name.lower() else ""
        vec = model.encode([prefix + query], normalize_embeddings=True, show_progress_bar=False)[0]
        return np.asarray(vec, dtype=np.float32).tolist()


class FastHashEmbedder(Embedder):
    """Stateless, zero-download L2-normalized n-gram hash embedder for CI/offline tests."""

    def __init__(self, n_features: int = 512) -> None:
        self._dim = n_features
        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
        )

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        mat = self._vectorizer.transform(texts).toarray().astype(np.float32)
        return mat.tolist()

    def embed_query(self, query: str) -> list[float]:
        vec = self._vectorizer.transform([query]).toarray()[0].astype(np.float32)
        return vec.tolist()


def build_embedder(backend: str, model_name: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    """Factory returning the requested Embedder backend."""
    if backend == "huggingface":
        return HuggingFaceEmbedder(model_name=model_name)
    if backend == "tfidf":
        return FastHashEmbedder()
    raise ValueError(f"Unsupported embedding backend: {backend}")
