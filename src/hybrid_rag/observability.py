"""Prometheus metrics, OpenTelemetry-compatible request tracing, and structured JSON logging."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from hybrid_rag.models import QueryResponse, TraceSpan

_OTEL_TRACER: Any = None
try:
    from opentelemetry import trace as _otel_trace

    _OTEL_TRACER = _otel_trace.get_tracer("hybrid_rag")
except Exception:  # pragma: no cover
    _OTEL_TRACER = None


def build_request_spans(resp: QueryResponse) -> tuple[str, list[TraceSpan]]:
    """Build W3C-style trace_id and stage spans for a QueryResponse (bridging to OpenTelemetry if configured)."""
    trace_id = resp.trace_id or uuid.uuid4().hex
    root_span_id = uuid.uuid4().hex[:16]
    lat = resp.latency

    if _OTEL_TRACER is not None:
        with _OTEL_TRACER.start_as_current_span("rag.query") as root_span:
            root_span.set_attribute("rag.strategy", resp.strategy)
            root_span.set_attribute("rag.cache_hit", resp.cache_hit)
            root_span.set_attribute("rag.model_used", resp.model_used)
            root_span.set_attribute("rag.prompt_tokens", resp.prompt_tokens)
            root_span.set_attribute("rag.completion_tokens", resp.completion_tokens)
            root_span.set_attribute("rag.estimated_cost_usd", resp.estimated_cost_usd)

    stage_pairs: list[tuple[str, float, dict[str, str | float | int | bool]]] = [
        ("rag.cache_lookup", lat.cache_lookup_ms, {"cache_hit": resp.cache_hit}),
        ("rag.embed_query", lat.embed_query_ms, {}),
        ("rag.dense_search", lat.dense_search_ms, {}),
        ("rag.sparse_search", lat.sparse_search_ms, {}),
        ("rag.fusion", lat.fusion_ms, {}),
        ("rag.rerank", lat.rerank_ms, {"retrieved_chunks": len(resp.retrieved_chunks)}),
        (
            "rag.generation",
            lat.generation_ms,
            {
                "model_used": resp.model_used,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "estimated_cost_usd": resp.estimated_cost_usd,
            },
        ),
    ]

    spans: list[TraceSpan] = [
        TraceSpan(
            name="rag.query",
            trace_id=trace_id,
            span_id=root_span_id,
            parent_span_id=None,
            duration_ms=round(float(lat.total_ms), 3),
            attributes={
                "strategy": resp.strategy,
                "cache_hit": resp.cache_hit,
                "insufficient_context": resp.insufficient_context,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "estimated_cost_usd": resp.estimated_cost_usd,
            },
        )
    ]
    for stage_name, ms, attrs in stage_pairs:
        if ms <= 0.0 and stage_name != "rag.cache_lookup":
            continue
        spans.append(
            TraceSpan(
                name=stage_name,
                trace_id=trace_id,
                span_id=uuid.uuid4().hex[:16],
                parent_span_id=root_span_id,
                duration_ms=round(float(ms), 3),
                attributes=attrs,
            )
        )
    return trace_id, spans


@contextmanager
def trace_span(name: str) -> Iterator[None]:
    """Context manager wrapping an OpenTelemetry span when opentelemetry-api is active."""
    if _OTEL_TRACER is not None:
        with _OTEL_TRACER.start_as_current_span(name):
            yield
    else:
        yield


class MetricsRegistry:
    """Thread-safe in-process Prometheus metrics, cost totals, and recent trace collector."""

    def __init__(self, max_traces: int = 200) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, int], int] = defaultdict(int)
        self._cache_hits = 0
        self._cache_misses = 0
        self._refusals = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_cost_usd = 0.0
        self._stage_sum_ms: dict[str, float] = defaultdict(float)
        self._stage_count: dict[str, int] = defaultdict(int)
        self._traces: deque[dict[str, object]] = deque(maxlen=max_traces)

    def record_http(self, endpoint: str, status_code: int) -> None:
        with self._lock:
            self._requests[(endpoint, status_code)] += 1

    def record_query(self, resp: QueryResponse) -> None:
        lat = resp.latency
        stages = {
            "cache_lookup": lat.cache_lookup_ms,
            "embed_query": lat.embed_query_ms,
            "dense_search": lat.dense_search_ms,
            "sparse_search": lat.sparse_search_ms,
            "fusion": lat.fusion_ms,
            "rerank": lat.rerank_ms,
            "generation": lat.generation_ms,
            "total": lat.total_ms,
        }
        trace_id = resp.trace_id or uuid.uuid4().hex
        with self._lock:
            if resp.cache_hit:
                self._cache_hits += 1
            else:
                self._cache_misses += 1
            if resp.insufficient_context:
                self._refusals += 1
            self._prompt_tokens += resp.prompt_tokens
            self._completion_tokens += resp.completion_tokens
            self._total_cost_usd += float(resp.estimated_cost_usd)
            for name, ms in stages.items():
                self._stage_sum_ms[name] += float(ms)
                self._stage_count[name] += 1
            self._traces.appendleft(
                {
                    "trace_id": trace_id,
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "query": resp.query,
                    "strategy": resp.strategy,
                    "model_used": resp.model_used,
                    "cache_hit": resp.cache_hit,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "estimated_cost_usd": resp.estimated_cost_usd,
                    "total_ms": lat.total_ms,
                    "spans": [s.model_dump() for s in resp.spans],
                }
            )

    def recent_traces(self, limit: int = 25) -> list[dict[str, object]]:
        with self._lock:
            return list(self._traces)[:limit]

    def cost_summary(self) -> dict[str, float | int]:
        with self._lock:
            total_queries = self._cache_hits + self._cache_misses
            return {
                "total_queries": total_queries,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "total_cost_usd": round(self._total_cost_usd, 6),
                "avg_cost_usd": round(self._total_cost_usd / total_queries, 6) if total_queries > 0 else 0.0,
            }

    def render_prometheus(self) -> str:
        lines = [
            "# HELP hybrid_rag_http_requests_total Total HTTP requests handled by endpoint and status.",
            "# TYPE hybrid_rag_http_requests_total counter",
        ]
        with self._lock:
            for (endpoint, status), count in sorted(self._requests.items()):
                lines.append(
                    f'hybrid_rag_http_requests_total{{endpoint="{endpoint}",status="{status}"}} {count}'
                )
            lines.extend([
                "# HELP hybrid_rag_cache_hits_total Total semantic cache hits.",
                "# TYPE hybrid_rag_cache_hits_total counter",
                f"hybrid_rag_cache_hits_total {self._cache_hits}",
                "# HELP hybrid_rag_cache_misses_total Total semantic cache misses.",
                "# TYPE hybrid_rag_cache_misses_total counter",
                f"hybrid_rag_cache_misses_total {self._cache_misses}",
                "# HELP hybrid_rag_refusals_total Total low-confidence refusals.",
                "# TYPE hybrid_rag_refusals_total counter",
                f"hybrid_rag_refusals_total {self._refusals}",
                "# HELP hybrid_rag_llm_tokens_total Total LLM tokens processed.",
                "# TYPE hybrid_rag_llm_tokens_total counter",
                f'hybrid_rag_llm_tokens_total{{type="prompt"}} {self._prompt_tokens}',
                f'hybrid_rag_llm_tokens_total{{type="completion"}} {self._completion_tokens}',
                "# HELP hybrid_rag_llm_cost_usd_total Total estimated LLM generation cost in USD.",
                "# TYPE hybrid_rag_llm_cost_usd_total counter",
                f"hybrid_rag_llm_cost_usd_total {self._total_cost_usd:.6f}",
                "# HELP hybrid_rag_stage_latency_ms_sum Sum of per-stage latencies in milliseconds.",
                "# TYPE hybrid_rag_stage_latency_ms_sum counter",
            ])
            for stage, total_ms in sorted(self._stage_sum_ms.items()):
                lines.append(f'hybrid_rag_stage_latency_ms_sum{{stage="{stage}"}} {total_ms:.3f}')
            lines.extend([
                "# HELP hybrid_rag_stage_latency_ms_count Number of stage observations.",
                "# TYPE hybrid_rag_stage_latency_ms_count counter",
            ])
            for stage, cnt in sorted(self._stage_count.items()):
                lines.append(f'hybrid_rag_stage_latency_ms_count{{stage="{stage}"}} {cnt}')
        return "\n".join(lines) + "\n"


def get_logger(name: str = "hybrid_rag") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def log_event(logger: logging.Logger, event: str, **fields: object) -> None:
    payload = {
        "ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "event": event,
        **fields,
    }
    logger.info(json.dumps(payload, default=str))
