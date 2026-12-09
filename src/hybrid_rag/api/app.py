"""FastAPI backend serving the Hybrid RAG API, SSE Streaming, Metrics, and Dashboard."""

from __future__ import annotations

import asyncio
import json
import secrets
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from hybrid_rag.cache import FeedbackStore, FeedbackSubmission, RateLimiter, SessionStore
from hybrid_rag.config import Settings
from hybrid_rag.evaluation import ALL_STRATEGIES, CORE_STRATEGIES, run_ablation_suite, sweep_hyperparameters
from hybrid_rag.ingestion import load_document_from_bytes
from hybrid_rag.ingestion.loader import _extract_markdown_metadata
from hybrid_rag.models import AblationReport, Document, QueryRequest, QueryResponse
from hybrid_rag.observability import MetricsRegistry, get_logger, log_event
from hybrid_rag.retrieval.pipeline import HybridRAGPipeline

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
ALLOWED_UPLOAD_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".pdf", ".json", ".html", ".htm"})


async def _validate_and_parse_upload(
    file: UploadFile,
    max_upload_bytes: int,
    extra_meta: dict[str, str],
) -> Document:
    safe_name = Path(file.filename or "upload.md").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext or 'none'}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}",
        )
    raw_bytes = await file.read(max_upload_bytes + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{safe_name}' is empty.")
    if len(raw_bytes) > max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file '{safe_name}' exceeds max size of {max_upload_bytes} bytes.",
        )
    doc = load_document_from_bytes(safe_name, raw_bytes)
    if extra_meta:
        doc.metadata.update(extra_meta)
    return doc


def create_app(
    settings: Settings | None = None,
    pipeline: HybridRAGPipeline | None = None,
) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    cfg = settings or Settings()
    session_store = SessionStore(db_path=cfg.sessions_db_path, max_history_turns=cfg.max_history_turns)
    rate_limiter = RateLimiter(db_path=cfg.rate_limit_db_path, rpm=cfg.rate_limit_rpm)
    feedback_store = FeedbackStore(db_path=cfg.feedback_db_path)
    metrics = MetricsRegistry()
    logger = get_logger()
    ingest_jobs: dict[str, dict[str, object]] = {}

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        rag = pipeline or HybridRAGPipeline(settings=cfg)
        await asyncio.to_thread(rag.ensure_corpus_loaded)
        application.state.pipeline = rag
        try:
            yield
        finally:
            session_store.close()
            rate_limiter.close()
            feedback_store.close()

    application = FastAPI(
        title="HybridRAG-Eval API",
        version="0.2.0",
        description="Evaluated Hybrid-Search RAG (Dense + BM25/FTS5 + RRF + Reranking + Semantic Cache)",
        lifespan=lifespan,
    )

    if cfg.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @application.middleware("http")
    async def observability_middleware(request: Request, call_next):
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        metrics.record_http(request.url.path, response.status_code)
        if cfg.json_logs:
            log_event(
                logger,
                "http_request",
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                status=response.status_code,
            )
        return response

    def _get_pipeline() -> HybridRAGPipeline:
        rag = getattr(application.state, "pipeline", None)
        if rag is None:
            rag = pipeline or HybridRAGPipeline(settings=cfg)
            rag.ensure_corpus_loaded()
            application.state.pipeline = rag
        return rag

    def _require_api_key(request: Request) -> None:
        if not cfg.api_key:
            return
        header_key = request.headers.get("x-api-key")
        auth = request.headers.get("authorization", "")
        bearer_key = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        provided = header_key or bearer_key or ""
        if not provided or not secrets.compare_digest(provided, cfg.api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    def _check_rate_limit(request: Request) -> None:
        if cfg.rate_limit_rpm <= 0:
            return
        client_id = request.client.host if request.client else "unknown"
        if not rate_limiter.allow(client_id):
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Try again shortly.",
                headers={"Retry-After": "60"},
            )

    def _attach_session_history(req: QueryRequest) -> QueryRequest:
        if req.session_id and not req.history:
            stored = session_store.get_turns(req.session_id)
            if stored:
                return req.model_copy(update={"history": stored})
        return req

    def _record_session_turn(session_id: str | None, user_query: str, answer: str) -> None:
        if session_id:
            session_store.append_turn_pair(session_id, user_query, answer)

    @application.get("/health")
    async def health() -> dict:
        rag = _get_pipeline()
        return {
            "status": "ok",
            "embedding_backend": rag.settings.embedding_backend,
            "embedding_model": rag.settings.embedding_model,
            "sparse_backend": rag.settings.sparse_backend,
            "qdrant_sparse_enabled": rag.settings.qdrant_sparse_enabled,
            "reranker_backend": rag.settings.reranker_backend,
            "llm_provider": rag.settings.llm_provider,
            "vector_store": rag.settings.vector_store_backend,
            "query_expansion_enabled": rag.settings.query_expansion_enabled,
            "min_relevance_score": rag.settings.min_relevance_score,
            "auth_enabled": bool(cfg.api_key),
            "rate_limit_rpm": cfg.rate_limit_rpm,
            "indexed_chunks": rag.vector_store.count(),
            "cache": rag.cache.stats() if rag.cache else None,
            "cost_summary": metrics.cost_summary(),
            "feedback": feedback_store.summary(),
        }

    @application.get("/api/traces", dependencies=[Depends(_require_api_key)])
    async def get_traces(limit: int = 25) -> dict:
        return {
            "cost_summary": metrics.cost_summary(),
            "traces": metrics.recent_traces(limit=limit),
        }

    @application.post(
        "/api/feedback",
        dependencies=[Depends(_require_api_key), Depends(_check_rate_limit)],
    )
    async def submit_feedback(sub: FeedbackSubmission) -> dict:
        rec = feedback_store.record_feedback(sub)
        return rec.model_dump()

    @application.get("/api/feedback", dependencies=[Depends(_require_api_key)])
    async def list_feedback(rating: Literal["up", "down"] | None = None, limit: int = 100) -> dict:
        records = feedback_store.list_feedback(rating=rating, limit=limit)
        return {
            "summary": feedback_store.summary(),
            "records": [r.model_dump() for r in records],
            "candidates": [r.candidate_case.model_dump() for r in records if r.candidate_case is not None],
        }

    @application.post("/api/feedback/{feedback_id}/promote", dependencies=[Depends(_require_api_key)])
    async def promote_feedback(feedback_id: str) -> dict:
        rag = _get_pipeline()
        promoted = feedback_store.promote_to_golden(feedback_id, rag.settings.golden_dataset_path)
        if promoted is None:
            raise HTTPException(status_code=404, detail=f"Feedback candidate '{feedback_id}' not found.")
        return {"promoted": True, "case": promoted.model_dump()}

    @application.get("/metrics", include_in_schema=False)
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(metrics.render_prometheus(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @application.post(
        "/api/query",
        response_model=QueryResponse,
        dependencies=[Depends(_require_api_key), Depends(_check_rate_limit)],
    )
    async def query_rag(req: QueryRequest) -> QueryResponse:
        rag = _get_pipeline()
        hydrated = _attach_session_history(req)
        resp = await rag.aquery(hydrated)
        metrics.record_query(resp)
        _record_session_turn(req.session_id, req.query, resp.answer)
        if cfg.json_logs:
            log_event(
                logger,
                "rag_query",
                strategy=resp.strategy,
                cache_hit=resp.cache_hit,
                insufficient_context=resp.insufficient_context,
                latency_ms=resp.latency.total_ms,
                citations=len(resp.citations),
            )
        return resp

    @application.post(
        "/api/query/stream",
        dependencies=[Depends(_require_api_key), Depends(_check_rate_limit)],
    )
    async def query_rag_stream(req: QueryRequest) -> StreamingResponse:
        rag = _get_pipeline()
        hydrated = _attach_session_history(req)

        async def event_stream() -> AsyncIterator[str]:
            try:
                async for ev in rag.aquery_stream(hydrated):
                    event_name = str(ev["event"])
                    data = ev["data"]
                    if event_name == "done" and isinstance(data, dict):
                        resp_obj = QueryResponse.model_validate(data)
                        metrics.record_query(resp_obj)
                        _record_session_turn(req.session_id, req.query, resp_obj.answer)
                    yield f"event: {event_name}\ndata: {json.dumps(data)}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.get("/api/sessions/{session_id}", dependencies=[Depends(_require_api_key)])
    async def get_session(session_id: str) -> dict:
        turns = session_store.get_turns(session_id)
        return {"session_id": session_id, "turns": [t.model_dump() for t in turns]}

    @application.delete("/api/sessions/{session_id}", dependencies=[Depends(_require_api_key)])
    async def clear_session(session_id: str) -> dict:
        cleared = session_store.clear_session(session_id)
        return {"session_id": session_id, "cleared": cleared}

    @application.get("/api/corpus", dependencies=[Depends(_require_api_key)])
    async def get_corpus() -> dict:
        rag = _get_pipeline()
        docs = rag.corpus_summary()
        return {
            "total_documents": len(docs),
            "total_chunks": rag.vector_store.count(),
            "documents": docs,
        }

    def _parse_extra_meta(metadata_json: str | None) -> dict[str, str]:
        if not (metadata_json and metadata_json.strip()):
            return {}
        try:
            parsed_meta = json.loads(metadata_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="metadata_json must be valid JSON.") from exc
        if not isinstance(parsed_meta, dict):
            raise HTTPException(status_code=400, detail="metadata_json must be a JSON object.")
        return {str(k): str(v) for k, v in parsed_meta.items() if v is not None}

    @application.post(
        "/api/ingest",
        dependencies=[Depends(_require_api_key), Depends(_check_rate_limit)],
    )
    async def ingest_file(
        file: UploadFile | None = File(default=None),
        title: str | None = Form(default=None),
        raw_text: str | None = Form(default=None),
        metadata_json: str | None = Form(default=None),
    ) -> dict:
        rag = _get_pipeline()
        docs: list[Document] = []
        extra_meta = _parse_extra_meta(metadata_json)

        if file is not None:
            docs.append(await _validate_and_parse_upload(file, cfg.max_upload_bytes, extra_meta))
        elif raw_text and raw_text.strip():
            encoded_len = len(raw_text.encode("utf-8"))
            if encoded_len > cfg.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Inline text exceeds max size of {cfg.max_upload_bytes} bytes.",
                )
            doc_title = (title or "Custom Runbook").strip()
            slug = doc_title.lower().replace(" ", "-")
            meta = _extract_markdown_metadata(raw_text.strip(), doc_type="markdown")
            meta.update(extra_meta)
            docs.append(
                Document(
                    doc_id=f"custom-{slug[:24]}",
                    title=doc_title,
                    source="inline-upload",
                    content=raw_text.strip(),
                    doc_type="markdown",
                    metadata=meta,
                )
            )
        else:
            raise HTTPException(status_code=400, detail="Provide either a file upload or raw_text.")

        added_chunks = await asyncio.to_thread(rag.ingest_documents, docs, False, True)
        return {
            "ingested_documents": [d.doc_id for d in docs],
            "chunks_added": added_chunks,
            "skipped_unchanged": rag.last_ingest_stats.get("skipped_unchanged", 0),
            "sanitized_docs": rag.last_ingest_stats.get("sanitized_docs", 0),
            "injection_flagged_docs": rag.last_ingest_stats.get("injection_flagged_docs", []),
            "total_chunks": rag.vector_store.count(),
        }

    @application.post(
        "/api/ingest/batch",
        dependencies=[Depends(_require_api_key), Depends(_check_rate_limit)],
    )
    async def ingest_batch(
        files: list[UploadFile] = File(...),
        metadata_json: str | None = Form(default=None),
    ) -> dict:
        rag = _get_pipeline()
        extra_meta = _parse_extra_meta(metadata_json)
        docs = [await _validate_and_parse_upload(f, cfg.max_upload_bytes, extra_meta) for f in files]

        job_id = f"job-{uuid.uuid4().hex[:10]}"
        ingest_jobs[job_id] = {
            "job_id": job_id,
            "status": "running",
            "doc_ids": [d.doc_id for d in docs],
            "chunks_added": 0,
            "error": None,
        }

        async def _run_job() -> None:
            try:
                added = await asyncio.to_thread(rag.ingest_documents, docs, False, True)
                ingest_jobs[job_id]["chunks_added"] = added
                ingest_jobs[job_id]["skipped_unchanged"] = rag.last_ingest_stats.get("skipped_unchanged", 0)
                ingest_jobs[job_id]["sanitized_docs"] = rag.last_ingest_stats.get("sanitized_docs", 0)
                ingest_jobs[job_id]["status"] = "completed"
            except Exception as exc:  # pragma: no cover
                ingest_jobs[job_id]["status"] = "failed"
                ingest_jobs[job_id]["error"] = str(exc)

        asyncio.create_task(_run_job())
        return ingest_jobs[job_id]

    @application.get("/api/ingest/jobs/{job_id}", dependencies=[Depends(_require_api_key)])
    async def get_ingest_job(job_id: str) -> dict:
        job = ingest_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Ingestion job '{job_id}' not found.")
        return job

    @application.delete("/api/corpus/{doc_id}", dependencies=[Depends(_require_api_key)])
    async def delete_corpus_document(doc_id: str) -> dict:
        rag = _get_pipeline()
        removed = await asyncio.to_thread(rag.delete_document, doc_id)
        if removed == 0:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {
            "deleted_doc_id": doc_id,
            "chunks_removed": removed,
            "total_chunks": rag.vector_store.count(),
        }

    @application.post(
        "/api/eval/run",
        response_model=AblationReport,
        dependencies=[Depends(_require_api_key)],
    )
    async def run_eval(
        top_k: int = 5,
        use_llm_judge: bool = False,
        split: Literal["all", "tune", "held_out"] = "all",
        include_extended: bool = False,
    ) -> AblationReport:
        rag = _get_pipeline()
        strats = ALL_STRATEGIES if include_extended else CORE_STRATEGIES
        return await asyncio.to_thread(
            run_ablation_suite,
            rag,
            None,
            strats,
            top_k,
            True,
            use_llm_judge,
            split,
        )

    @application.get("/api/eval/latest", dependencies=[Depends(_require_api_key)])
    async def get_latest_eval():
        rag = _get_pipeline()
        report_path = Path(rag.settings.reports_dir) / "latest_ablation.json"
        if not report_path.exists():
            return JSONResponse(
                status_code=404,
                content={"detail": "No evaluation report generated yet. Run /api/eval/run first."},
            )
        return AblationReport.model_validate_json(report_path.read_text(encoding="utf-8"))

    @application.post("/api/eval/tune", dependencies=[Depends(_require_api_key)])
    async def run_tune(max_cases: int = 8) -> dict:
        rag = _get_pipeline()
        save_path = Path(rag.settings.reports_dir) / "tuning_results.json"
        trials = await asyncio.to_thread(
            sweep_hyperparameters,
            rag.settings,
            (350, 450),
            (20, 60),
            ((1.0, 1.0), (1.0, 1.5)),
            "hybrid_rrf_rerank",
            5,
            max_cases,
            save_path,
        )
        return {"trials": [t.model_dump() for t in trials]}

    @application.get("/api/eval/tuning", dependencies=[Depends(_require_api_key)])
    async def get_tuning_results() -> dict:
        rag = _get_pipeline()
        tune_path = Path(rag.settings.reports_dir) / "tuning_results.json"
        if not tune_path.exists():
            return {"trials": []}
        return {"trials": json.loads(tune_path.read_text(encoding="utf-8"))}

    @application.delete("/api/cache", dependencies=[Depends(_require_api_key)])
    async def clear_cache() -> dict:
        rag = _get_pipeline()
        if rag.cache is None:
            return {"cleared": 0, "cache_enabled": False}
        cleared = rag.cache.clear()
        return {"cleared": cleared, "cache_enabled": True}

    if UI_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

        @application.get("/", include_in_schema=False)
        async def serve_dashboard():
            return FileResponse(str(UI_DIR / "index.html"))

    return application


app = create_app()
