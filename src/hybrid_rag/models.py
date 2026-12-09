"""Shared Pydantic data models for ingestion, retrieval, generation, and evaluation."""

from typing import Literal

from pydantic import BaseModel, Field

RetrievalStrategy = Literal[
    "dense_only",
    "sparse_only",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
    "hybrid_parent_doc",
    "hybrid_metadata_routed",
    "hybrid_mmr_rerank",
    "hybrid_hyde_rerank",
    "hybrid_multiquery_rerank",
]


class Document(BaseModel):
    """Represents an ingested source document prior to chunking."""

    doc_id: str
    title: str
    source: str
    content: str
    doc_type: str = "markdown"
    metadata: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Represents a section-aware chunk stored in vector and BM25 indexes."""

    chunk_id: str
    doc_id: str
    title: str
    source: str
    section: str
    chunk_index: int
    text: str
    char_start: int = 0
    char_end: int = 0
    metadata: dict[str, str] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A retrieved chunk with transparent per-stage score attribution."""

    chunk: Chunk
    final_score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    sparse_score: float | None = None
    sparse_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class StageLatency(BaseModel):
    """Stage-by-stage timing breakdown in milliseconds."""

    cache_lookup_ms: float = 0.0
    embed_query_ms: float = 0.0
    dense_search_ms: float = 0.0
    sparse_search_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class ChatTurn(BaseModel):
    """A single turn in a multi-turn conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class QueryRequest(BaseModel):
    """API request payload for RAG query execution."""

    query: str = Field(..., min_length=2)
    strategy: RetrievalStrategy = "hybrid_rrf_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    use_cache: bool = True
    filters: dict[str, str | list[str]] | None = None
    min_score: float | None = None
    expand_query: bool | None = None
    history: list[ChatTurn] = Field(default_factory=list)
    session_id: str | None = None


class TraceSpan(BaseModel):
    """OpenTelemetry-compatible stage span recorded for observability per request."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    duration_ms: float = 0.0
    attributes: dict[str, str | float | int | bool] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    """Complete RAG response with citations, retrieved evidence, and telemetry."""

    query: str
    condensed_query: str | None = None
    expanded_query: str | None = None
    session_id: str | None = None
    strategy: RetrievalStrategy
    answer: str
    citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    unentailed_citations: list[str] = Field(default_factory=list)
    citation_entailment_rate: float | None = None
    insufficient_context: bool = False
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    cache_hit: bool = False
    cache_similarity: float | None = None
    model_used: str = "mock"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency: StageLatency = Field(default_factory=StageLatency)
    trace_id: str | None = None
    spans: list[TraceSpan] = Field(default_factory=list)


class GoldenCase(BaseModel):
    """Single ground-truth evaluation example."""

    case_id: str
    query: str
    category: str  # e.g., exact_error_code, conceptual, procedural, paraphrase, multi_hop, conflicting_stale, out_of_scope
    expected_doc_ids: list[str]
    expected_keywords: list[str]
    reference_answer: str
    expected_sections: list[str] = Field(default_factory=list)
    unanswerable: bool = False
    split: Literal["tune", "held_out"] = "held_out"


class ConfidenceInterval(BaseModel):
    """Bootstrap 95% confidence interval for an aggregated metric."""

    mean: float
    ci_low: float
    ci_high: float
    n: int


class RefusalCurvePoint(BaseModel):
    """Precision/recall point at a candidate refusal score threshold."""

    threshold: float
    precision: float
    recall: float
    f1: float
    false_refusal_rate: float


class RefusalCalibration(BaseModel):
    """Refusal threshold sweep across answerable vs unanswerable queries."""

    strategy: RetrievalStrategy
    best_threshold: float
    best_f1: float
    unanswerable_count: int
    answerable_count: int
    curve: list[RefusalCurvePoint] = Field(default_factory=list)


class CaseEvalResult(BaseModel):
    """Evaluation scores for one golden query under a specific strategy."""

    case_id: str
    category: str
    split: Literal["tune", "held_out"] = "held_out"
    query: str
    recall_at_k: float
    precision_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevance: float
    latency_ms: float
    cost_usd: float
    retrieved_doc_ids: list[str]
    answer_preview: str
    top_score: float = 0.0
    citation_entailment_rate: float | None = None
    section_hit_at_k: float | None = None
    unanswerable: bool = False
    refused_correctly: bool | None = None


class CategorySummary(BaseModel):
    """Aggregated benchmark metrics for a single golden query category."""

    category: str
    num_cases: int
    recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevance: float
    p50_latency_ms: float
    p95_latency_ms: float


class StrategySummary(BaseModel):
    """Aggregated benchmark metrics for a single retrieval strategy."""

    strategy: RetrievalStrategy
    num_cases: int
    recall_at_k: float
    precision_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevance: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_cost_usd: float
    section_hit_rate: float | None = None
    citation_entailment_rate: float | None = None
    refusal_accuracy: float | None = None
    confidence_intervals: dict[str, ConfidenceInterval] = Field(default_factory=dict)
    by_category: dict[str, CategorySummary] = Field(default_factory=dict)
    cases: list[CaseEvalResult] = Field(default_factory=list)


class BaselineDiff(BaseModel):
    """Metric deltas comparing current evaluation against saved baseline_ablation.json."""

    strategy: RetrievalStrategy
    recall_delta: float
    mrr_delta: float
    ndcg_delta: float
    context_precision_delta: float
    context_recall_delta: float
    faithfulness_delta: float
    answer_relevance_delta: float
    p95_latency_delta_ms: float


class GateCheckResult(BaseModel):
    """Result of CI regression gate check against configured thresholds."""

    passed: bool
    failures: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    checked_strategy: RetrievalStrategy
    mrr_diff_vs_dense: ConfidenceInterval | None = None
    mrr_p_value_vs_dense: float | None = None
    thresholds_applied: dict[str, float | bool] = Field(default_factory=dict)


class EmbedderAblationRow(BaseModel):
    """Benchmark row comparing embedding backends/models (e.g. bge-small vs larger/hash)."""

    embedding_backend: str
    embedding_model: str
    embedding_dim: int
    strategy: RetrievalStrategy
    num_cases: int
    recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    context_recall: float
    p50_latency_ms: float
    p95_latency_ms: float


class AblationReport(BaseModel):
    """Full multi-strategy ablation benchmark and regression gate outcome."""

    timestamp_utc: str
    embedding_backend: str
    embedding_model: str = ""
    reranker_backend: str
    llm_provider: str
    top_k: int
    split: Literal["all", "tune", "held_out"] = "all"
    summaries: list[StrategySummary]
    gate_check: GateCheckResult | None = None
    refusal_calibration: RefusalCalibration | None = None
    baseline_diffs: list[BaselineDiff] = Field(default_factory=list)
    embedder_comparison: list[EmbedderAblationRow] = Field(default_factory=list)
