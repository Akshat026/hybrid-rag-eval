"""FastAPI backend serving the Hybrid RAG API and Interactive Eval Dashboard."""

from __future__ import annotations

import asyncio
import json
import secrets
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from hybrid_rag.config import Settings
from hybrid_rag.evaluation import run_ablation_suite
from hybrid_rag.ingestion import load_document_from_bytes
from hybrid_rag.ingestion.loader import _extract_markdown_metadata
from hybrid_rag.models import AblationReport, ChatTurn, Document, QueryRequest, QueryResponse
from hybrid_rag.retrieval.pipeline import HybridRAGPipeline

UI_DIR = Path(__file__).resolve().parents[1] / "ui"
ALLOWED_UPLOAD_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".pdf", ".json"})
_SENTINEL = object()


async def _iter_sync_stream(gen_fn) -> AsyncIterator[dict[str, object]]:
    """Bridge a synchronous iterator into an async iterator without blocking the event loop."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[object] = asyncio.Queue()

    def _worker() -> None:
        try:
            for item in gen_fn():
                loop.call_soon_threadsafe(queue.put_nowait, item)
        except Exception as exc:  # pragma: no cover - surfaced via error event
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, _SENTINEL)

    threading.Thread(target=_worker, daemon=True).start()
    while True:
        item = await queue.get()
        if item is _SENTINEL:
            break
        if isinstance(item, Exception):
            raise item
        yield item  # type: ignore[misc]


def create_app(
    settings: Settings | None = None,
    pipeline: HybridRAGPipeline | None = None,
) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    cfg = settings or Settings()
    sessions: dict[str, list[ChatTurn]] = {}
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)
    rate_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        rag = pipeline or HybridRAGPipeline(settings=cfg)
        await asyncio.to_thread(rag.ensure_corpus_loaded)
        application.state.pipeline = rag
        yield

    application = FastAPI(
        title="HybridRAG-Eval API",
        version="0.1.0",
        description="Evaluated Hybrid-Search RAG (Dense + BM25 + RRF + Reranking + Semantic Cache)",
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
        now = time.monotonic()
        cutoff = now - 60.0
        with rate_lock:
            bucket = rate_buckets[client_id]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= cfg.rate_limit_rpm:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Try again shortly.",
                    headers={"Retry-After": "60"},
                )
            bucket.append(now)

    def _attach_session_history(req: QueryRequest) -> QueryRequest:
        if req.session_id and not req.history:
            stored = sessions.get(req.session_id, [])
            if stored:
                return req.model_copy(update={"history": list(stored)})
        return req

    def _record_session_turn(session_id: str | None, user_query: str, answer: str) -> None:
        if not session_id:
            return
        turns = sessions.setdefault(session_id, [])
        turns.append(ChatTurn(role="user", content=user_query))
        turns.append(ChatTurn(role="assistant", content=answer))
        max_items = max(2, cfg.max_history_turns * 2)
        if len(turns) > max_items:
            del turns[:-max_items]

    @application.get("/health")
    async def health() -> dict:
        rag = _get_pipeline()
        return {
            "status": "ok",
            "embedding_backend": rag.settings.embedding_backend,
            "embedding_model": rag.settings.embedding_model,
            "sparse_backend": rag.settings.sparse_backend,
            "reranker_backend": rag.settings.reranker_backend,
            "llm_provider": rag.settings.llm_provider,
            "vector_store": rag.settings.vector_store_backend,
            "query_expansion_enabled": rag.settings.query_expansion_enabled,
            "min_relevance_score": rag.settings.min_relevance_score,
            "auth_enabled": bool(cfg.api_key),
            "rate_limit_rpm": cfg.rate_limit_rpm,
            "indexed_chunks": rag.vector_store.count(),
            "cache": rag.cache.stats() if rag.cache else None,
        }

    @application.post(
        "/api/query",
        response_model=QueryResponse,
        dependencies=[Depends(_require_api_key), Depends(_check_rate_limit)],
    )
    async def query_rag(req: QueryRequest) -> QueryResponse:
        rag = _get_pipeline()
        hydrated = _attach_session_history(req)
        resp = await asyncio.to_thread(rag.query, hydrated)
        _record_session_turn(req.session_id, req.query, resp.answer)
        return resp

    @application.post(
        "/api/query/stream",
        dependencies=[Depends(_require_api_key), Depends(_check_rate_limit)],
    )
    async def query_rag_stream(req: QueryRequest) -> StreamingResponse:
        rag = _get_pipeline()
        hydrated = _attach_session_history(req)

        async def event_stream() -> AsyncIterator[str]:
            def _run() -> Iterator[dict[str, object]]:
                return rag.query_stream(hydrated)

            try:
                async for ev in _iter_sync_stream(_run):
                    event_name = str(ev["event"])
                    data = ev["data"]
                    if event_name == "done" and isinstance(data, dict):
                        _record_session_turn(req.session_id, req.query, str(data.get("answer", "")))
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
        turns = sessions.get(session_id, [])
        return {"session_id": session_id, "turns": [t.model_dump() for t in turns]}

    @application.delete("/api/sessions/{session_id}", dependencies=[Depends(_require_api_key)])
    async def clear_session(session_id: str) -> dict:
        existed = session_id in sessions
        sessions.pop(session_id, None)
        return {"session_id": session_id, "cleared": existed}

    @application.get("/api/corpus", dependencies=[Depends(_require_api_key)])
    async def get_corpus() -> dict:
        rag = _get_pipeline()
        docs = rag.corpus_summary()
        return {
            "total_documents": len(docs),
            "total_chunks": rag.vector_store.count(),
            "documents": docs,
        }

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
        extra_meta: dict[str, str] = {}
        if metadata_json and metadata_json.strip():
            try:
                parsed_meta = json.loads(metadata_json)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail="metadata_json must be valid JSON.") from exc
            if not isinstance(parsed_meta, dict):
                raise HTTPException(status_code=400, detail="metadata_json must be a JSON object.")
            extra_meta = {str(k): str(v) for k, v in parsed_meta.items() if v is not None}

        if file is not None:
            safe_name = Path(file.filename or "upload.md").name
            ext = Path(safe_name).suffix.lower()
            if ext not in ALLOWED_UPLOAD_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file extension '{ext or 'none'}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}",
                )
            raw_bytes = await file.read(cfg.max_upload_bytes + 1)
            if not raw_bytes:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            if len(raw_bytes) > cfg.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded file exceeds max size of {cfg.max_upload_bytes} bytes.",
                )
            doc = load_document_from_bytes(safe_name, raw_bytes)
            if extra_meta:
                doc.metadata.update(extra_meta)
            docs.append(doc)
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

        added_chunks = await asyncio.to_thread(rag.ingest_documents, docs, False)
        return {
            "ingested_documents": [d.doc_id for d in docs],
            "chunks_added": added_chunks,
            "total_chunks": rag.vector_store.count(),
        }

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
    async def run_eval(top_k: int = 5) -> AblationReport:
        rag = _get_pipeline()
        return await asyncio.to_thread(
            run_ablation_suite,
            rag,
            None,
            ("dense_only", "sparse_only", "hybrid_rrf", "hybrid_rrf_rerank"),
            top_k,
            True,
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
