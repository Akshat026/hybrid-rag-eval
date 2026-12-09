"""Lightweight Prometheus metrics exposition and structured JSON logging."""

from __future__ import annotations

import json
import logging
import threading
from collections import defaultdict
from datetime import UTC, datetime

from hybrid_rag.models import QueryResponse


class MetricsRegistry:
    """Thread-safe in-process Prometheus metrics collector."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, int], int] = defaultdict(int)
        self._cache_hits = 0
        self._cache_misses = 0
        self._refusals = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._stage_sum_ms: dict[str, float] = defaultdict(float)
        self._stage_count: dict[str, int] = defaultdict(int)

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
        with self._lock:
            if resp.cache_hit:
                self._cache_hits += 1
            else:
                self._cache_misses += 1
            if resp.insufficient_context:
                self._refusals += 1
            self._prompt_tokens += resp.prompt_tokens
            self._completion_tokens += resp.completion_tokens
            for name, ms in stages.items():
                self._stage_sum_ms[name] += float(ms)
                self._stage_count[name] += 1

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
