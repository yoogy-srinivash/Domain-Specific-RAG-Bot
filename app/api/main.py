"""FastAPI backend entrypoint for the Domain-Specific Hybrid RAG Platform."""

from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import anyio
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.schemas import DocumentSummary, QueryRequest, QueryResponse, UploadResponse
from app.api.service import RAGService
from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger("api")


def _safe_filename(filename: str) -> str:
    """Strip directory traversal and restrict to safe filename characters."""
    name = Path(filename or "upload").name
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(name).stem).strip("._") or "document"
    ext = Path(name).suffix.lower()
    return f"{stem}{ext}"


def create_app(service_override: Optional[RAGService] = None) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if service_override is not None:
            app.state.rag_service = service_override
        else:
            logger.info("Initializing RAGService once during startup...")
            app.state.rag_service = RAGService()
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Evaluation-driven, hallucination-aware Hybrid RAG platform "
            "with Dense + BM25 + RRF retrieval, Cross-Encoder reranking, "
            "pre-generation evidence gating, and claim-level citation verification."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.exception("Unhandled error for request %s: %s", req_id, exc)
            return JSONResponse(
                status_code=500,
                content={
                    "error": "internal_server_error",
                    "detail": "An unexpected server error occurred.",
                    "request_id": req_id,
                },
                headers={"X-Request-ID": req_id},
            )
        response.headers["X-Request-ID"] = req_id
        return response

    def get_service(request: Request) -> RAGService:
        svc = getattr(request.app.state, "rag_service", None)
        if svc is None:
            if service_override is not None:
                return service_override
            svc = RAGService()
            request.app.state.rag_service = svc
        return svc

    @app.get("/api/v1/health")
    async def health(request: Request):
        svc = get_service(request)
        return await anyio.to_thread.run_sync(svc.health_status)

    @app.get("/api/v1/documents", response_model=list[DocumentSummary])
    async def list_documents(request: Request):
        svc = get_service(request)
        docs = await anyio.to_thread.run_sync(svc.vector_store.list_documents)
        return docs

    @app.post("/api/v1/documents/upload", response_model=UploadResponse)
    async def upload_document(request: Request, file: UploadFile = File(...)):
        svc = get_service(request)
        safe_name = _safe_filename(file.filename or "")
        ext = Path(safe_name).suffix.lower()
        allowed = {e.lower() for e in settings.allowed_extensions}
        if ext not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: {sorted(allowed)}",
            )

        content = await file.read()
        max_bytes = settings.max_upload_size_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum size limit of {settings.max_upload_size_mb} MB.",
            )
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        dest_dir = Path(settings.user_uploads_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        # Compute content hash before writing to prevent silent overwrites (AUD-01)
        from app.ingestion.loader import compute_sha256

        file_hash = compute_sha256(content)
        if svc.vector_store.has_content_hash(file_hash):
            return UploadResponse(
                status="skipped",
                source=safe_name,
                chunks_indexed=0,
                reason="duplicate",
            )

        # Disambiguate colliding filename when content differs so existing files are preserved
        dest_path = dest_dir / safe_name
        if dest_path.exists():
            stem = Path(safe_name).stem
            ext_part = Path(safe_name).suffix
            safe_name = f"{stem}_{file_hash[:8]}{ext_part}"
            dest_path = dest_dir / safe_name

        # Write atomically to a temp file and clean up on ingestion failure
        tmp_path = dest_dir / f".tmp_{uuid.uuid4().hex}_{safe_name}"
        try:
            tmp_path.write_bytes(content)
            tmp_path.replace(dest_path)
            res = await anyio.to_thread.run_sync(svc.ingestion.ingest_file, dest_path)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if dest_path.exists():
                dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return UploadResponse(**res)

    @app.delete("/api/v1/documents/{doc_id}")
    async def delete_document(request: Request, doc_id: str):
        svc = get_service(request)
        res = await anyio.to_thread.run_sync(svc.ingestion.delete_document, doc_id)
        if res["deleted_chunks"] == 0 and not res.get("deleted_files"):
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {"status": "deleted", "identifier": doc_id, **res}

    @app.post("/api/v1/documents/reindex")
    async def reindex_documents(request: Request):
        svc = get_service(request)
        res = await anyio.to_thread.run_sync(
            lambda: svc.ingestion.ingest_directory(reindex=True)
        )
        return res

    @app.post("/api/v1/query", response_model=QueryResponse)
    async def query(request: Request, payload: QueryRequest):
        svc = get_service(request)
        result = await anyio.to_thread.run_sync(svc.answer_query, payload)
        return QueryResponse(**result.to_dict())

    @app.post("/api/v1/query/stream")
    async def query_stream(request: Request, payload: QueryRequest):
        svc = get_service(request)
        return StreamingResponse(
            svc.stream_query(payload),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/v1/history")
    async def history(request: Request, limit: int = 50):
        svc = get_service(request)
        rows = await anyio.to_thread.run_sync(svc.query_logger.get_history, limit)
        err = getattr(svc.query_logger, "last_error", None)
        return {
            "items": rows,
            "count": len(rows),
            "db_status": "error" if err else "ok",
            "db_error": err,
        }

    @app.get("/api/v1/metrics")
    async def metrics(request: Request):
        svc = get_service(request)
        return await anyio.to_thread.run_sync(svc.get_metrics)

    return app


app = create_app()
