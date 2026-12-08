# Observability, OpenTelemetry Tracing & SLO Error Budget Guide

**Service Scope:** RAG API, Vector Databases, LLM Gateways  
**Document ID:** `observability-slo-guide`  
**Owner:** Observability & Platform Team  

## 1. Golden Signals & RAG Pipeline Telemetry

Every production RAG request must emit a structured OpenTelemetry span tree with correlation ID (`trace_id`, `request_id`) breaking down each stage:
1. `rag.cache_lookup`: Hit/miss boolean, cosine similarity score of closest cached query, lookup latency (`ms`).
2. `rag.embed_query`: Embedding model name, token count, latency (`ms`).
3. `rag.retrieve_dense` & `rag.retrieve_sparse`: Candidate count (`k`), top raw score, vector DB latency.
4. `rag.fusion_rerank`: RRF candidate overlap count, cross-encoder rerank latency, final `top_k` scores.
5. `rag.llm_generate`: Provider/model, prompt tokens, completion tokens, TTFT (time to first token), estimated cost in USD.

## 2. Defining SLOs & Multi-Window Burn Rate Alerts

- **Availability SLO:** `99.9%` successful non-5xx responses over a rolling 30-day window (43.2 minutes allowed downtime/month).
- **Latency SLO:** `95%` of uncached hybrid-search + rerank queries complete under `1800 ms` (`p95 <= 1.8s`), and `99%` of semantic-cache hits complete under `50 ms`.
- **Quality Regression SLO (CI Gate):** Offline evaluation on the golden set must maintain `Recall@5 >= 0.85`, `MRR@5 >= 0.75`, and `Faithfulness >= 0.75`.
- Alert using **multi-window burn-rate alerts** (e.g., 14.4x burn rate over 1h AND 5m) rather than naive static threshold alerts, reducing false-positive paging at night.

## 3. High-Cardinality Label Pitfalls

Never put unbounded values (`user_id`, `query_text`, `document_id`, `request_id`) into Prometheus metric labels—high cardinality causes TSDB OOM crashes. Put high-cardinality attributes in **OpenTelemetry trace span attributes** and structured JSON logs, and keep Prometheus labels bounded (`strategy`, `model`, `status_code`, `cache_hit`).
