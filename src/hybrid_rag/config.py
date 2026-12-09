"""Application settings and pricing configuration."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Embedding & Reranker
    embedding_backend: Literal["huggingface", "tfidf"] = "huggingface"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_backend: Literal["cross-encoder", "lexical", "none"] = "cross-encoder"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Vector Store
    vector_store_backend: Literal["qdrant", "memory"] = "qdrant"
    qdrant_path: str = str(PROJECT_ROOT / "data" / "qdrant_db")
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "hybrid_rag_chunks"

    # Sparse retrieval persistence & backend
    sparse_backend: Literal["bm25", "fts5"] = "bm25"
    bm25_index_path: str = str(PROJECT_ROOT / "data" / "bm25_index.json")
    fts5_db_path: str = str(PROJECT_ROOT / "data" / "sparse_fts5.db")
    qdrant_sparse_enabled: bool = False

    # LLM Provider
    llm_provider: Literal["mock", "gemini", "openai", "ollama"] = "mock"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    # Semantic Cache
    cache_enabled: bool = True
    cache_backend: Literal["sqlite", "qdrant"] = "sqlite"
    cache_similarity_threshold: float = 0.92
    cache_ttl_seconds: int = 86400
    cache_max_entries: int = 1000
    cache_db_path: str = str(PROJECT_ROOT / "data" / "semantic_cache.db")

    # Chunking & Retrieval defaults
    chunk_size: int = 450
    chunk_overlap: int = 80
    chunk_unit: Literal["chars", "tokens"] = "chars"
    contextual_embeddings: bool = True
    top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    query_expansion_enabled: bool = True
    min_relevance_score: float | None = None
    mmr_lambda: float = 0.70
    mmr_dedup_threshold: float = 0.92
    parent_max_chars: int = 1800
    entailment_check_enabled: bool = True
    entailment_backend: Literal["lexical", "nli"] = "lexical"
    entailment_nli_model: str = "cross-encoder/nli-deberta-v3-small"
    entailment_threshold: float = 0.45

    # Corpus & Eval defaults
    corpus_dir: str = str(PROJECT_ROOT / "data" / "corpus")
    golden_dataset_path: str = str(PROJECT_ROOT / "data" / "eval" / "golden_dataset.json")
    thresholds_path: str = str(PROJECT_ROOT / "config" / "eval_thresholds.yaml")
    reports_dir: str = str(PROJECT_ROOT / "reports")

    # API Security, Upload & Conversation Hardening
    api_key: str | None = None
    cors_origins: list[str] = ["http://localhost:8000", "http://127.0.0.1:8000"]
    max_upload_bytes: int = 5 * 1024 * 1024
    rate_limit_rpm: int = 0
    rate_limit_db_path: str = str(PROJECT_ROOT / "data" / "rate_limits.db")
    sessions_db_path: str = str(PROJECT_ROOT / "data" / "sessions.db")
    feedback_db_path: str = str(PROJECT_ROOT / "data" / "feedback.db")
    doc_hashes_path: str = str(PROJECT_ROOT / "data" / "doc_hashes.json")
    sanitize_ingested_docs: bool = True
    max_history_turns: int = 6
    json_logs: bool = False


# Approximate USD per 1M tokens for transparent cost estimation
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "mock": (0.0, 0.0),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "ollama": (0.0, 0.0),
}


def estimate_cost_usd(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate query generation cost in USD based on token counts."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_name, (0.15, 0.60))
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000, 6)
