# FastAPI Production Async, Event-Loop Blocking & Connection Pooling Guide

**Service Scope:** Python 3.12 / FastAPI / Uvicorn / SQLAlchemy Async  
**Document ID:** `fastapi-production-guide`  
**Owner:** Core Backend Architecture  

## 1. Event-Loop Starvation in `async def` Routes

In FastAPI, endpoints declared with `async def` run directly on the single-threaded `asyncio` event loop. Calling synchronous blocking I/O (such as `requests.get()`, `time.sleep()`, synchronous `psycopg2`, or CPU-heavy JSON/embedding inference) inside an `async def` handler freezes **every concurrent request** on that worker process.

### Rules for Non-Blocking Concurrency
- **CPU-bound or sync SDK calls:** Declare the endpoint as plain `def` so FastAPI automatically dispatches it to the AnyIO worker threadpool (default 40 threads), or explicitly wrap calls in `await asyncio.to_thread(fn, *args)`.
- **HTTP egress:** Always use a shared `httpx.AsyncClient` initialized once inside the FastAPI `lifespan` context manager—never instantiate `httpx.AsyncClient()` per request, which leaks ephemeral TCP ports (`TIME_WAIT`) and skips TLS session reuse.
- **CPU-heavy ML inference:** Offload embedding/reranker inference to `run_in_executor` with a bounded `ThreadPoolExecutor` or dedicated worker queue to prevent event-loop stalls and OOM spikes.

## 2. Handling HTTP 422 Validation & Streaming SSE Timeouts

- **HTTP 422 Unprocessable Entity:** Raised automatically by Pydantic v2 when request body/query types fail validation. Override `RequestValidationError` handler to log structured field errors (`exc.errors()`) without leaking internal schema paths to untrusted clients.
- **Server-Sent Events (`StreamingResponse`):** When streaming LLM tokens, disable proxy buffering by returning header `X-Accel-Buffering: no` and emit periodic `: keepalive\n\n` comments every 15 seconds so intermediate CDNs/ALB proxies do not sever idle streams.

## 3. SQLAlchemy Async Connection Pool Exhaustion (`TimeoutError: QueuePool limit`)

If you see `sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached`, connections are either undersized or held open across slow external API calls:
- Never hold an open DB transaction while calling an external LLM API. Fetch required state, close/commit the session, call the LLM, then open a short-lived transaction to persist results.
- Set `pool_pre_ping=True` and `pool_recycle=1800` to avoid stale TCP connections closed by RDS/PgBouncer.
- Keep `pool_size * uvicorn_workers <= 0.8 * max_connections` on PostgreSQL (or route through PgBouncer in `transaction` pooling mode).
