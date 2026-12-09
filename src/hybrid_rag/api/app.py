"""FastAPI backend serving the Hybrid RAG API and Interactive Eval Dashboard."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from hybrid_rag.config import Settings
from hybrid_rag.evaluation import run_ablation_suite
from hybrid_rag.ingestion import load_document_from_bytes
from hybrid_rag.ingestion.loader import _extract_markdown_metadata
from hybrid_rag.models import AblationReport, Document, QueryRequest, QueryResponse
from hybrid_rag.retrieval.pipeline import HybridRAGPipeline

UI_DIR = Path(__file__).resolve().parents[1] / "ui"


def create_app(
    settings: Settings | None = None,
    pipeline: HybridRAGPipeline | None = None,
) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    cfg = settings or Settings()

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

    def _get_pipeline() -> HybridRAGPipeline:
        rag = getattr(application.state, "pipeline", None)
        if rag is None:
            rag = pipeline or HybridRAGPipeline(settings=cfg)
            rag.ensure_corpus_loaded()
            application.state.pipeline = rag
        return rag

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
            "indexed_chunks": rag.vector_store.count(),
            "cache": rag.cache.stats() if rag.cache else None,
        }

    @application.post("/api/query", response_model=QueryResponse)
    async def query_rag(req: QueryRequest) -> QueryResponse:
        rag = _get_pipeline()
        return await asyncio.to_thread(rag.query, req)

    @application.get("/api/corpus")
    async def get_corpus() -> dict:
        rag = _get_pipeline()
        docs = rag.corpus_summary()
        return {
            "total_documents": len(docs),
            "total_chunks": rag.vector_store.count(),
            "documents": docs,
        }

    @application.post("/api/ingest")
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
            raw_bytes = await file.read()
            if not raw_bytes:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            doc = load_document_from_bytes(file.filename or "upload.md", raw_bytes)
            if extra_meta:
                doc.metadata.update(extra_meta)
            docs.append(doc)
        elif raw_text and raw_text.strip():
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

    @application.delete("/api/corpus/{doc_id}")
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

    @application.post("/api/eval/run", response_model=AblationReport)
    async def run_eval(top_k: int = 5) -> AblationReport:
        rag = _get_pipeline()
        return await asyncio.to_thread(run_ablation_suite, rag, None, ("dense_only", "sparse_only", "hybrid_rrf", "hybrid_rrf_rerank"), top_k, True)

    @application.get("/api/eval/latest")
    async def get_latest_eval():
        rag = _get_pipeline()
        report_path = Path(rag.settings.reports_dir) / "latest_ablation.json"
        if not report_path.exists():
            return JSONResponse(status_code=404, content={"detail": "No evaluation report generated yet. Run /api/eval/run first."})
        return AblationReport.model_validate_json(report_path.read_text(encoding="utf-8"))

    @application.delete("/api/cache")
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
