"""Pydantic request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from app.config import RetrievalMode


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    retrieval_mode: Optional[RetrievalMode] = None
    model: Optional[str] = None
    dense_top_k: Optional[int] = Field(default=None, ge=1, le=100)
    bm25_top_k: Optional[int] = Field(default=None, ge=1, le=100)
    rrf_k: Optional[int] = Field(default=None, ge=1, le=500)
    rerank_candidates: Optional[int] = Field(default=None, ge=1, le=100)
    final_top_k: Optional[int] = Field(default=None, ge=1, le=20)
    enable_evidence_gate: Optional[bool] = None
    enable_verification: Optional[bool] = None
    source_filter: Optional[str] = None
    history: list[dict[str, str]] = Field(default_factory=list)


class ReferenceItem(BaseModel):
    index: int
    chunk_id: str
    document_id: str
    source: str
    page: int
    section_heading: str = ""
    excerpt: str
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    reranker_score: Optional[float] = None


class QueryResponse(BaseModel):
    query_id: str
    question: str
    rewritten_query: Optional[str] = None
    answer: str
    references: list[dict[str, Any]]
    evidence: dict[str, Any]
    verification: dict[str, Any]
    refusal_reason: str
    abstained: bool
    retrieval_mode: str
    model_name: str
    retrieved_chunks: list[dict[str, Any]]
    latency: dict[str, float]


class DocumentSummary(BaseModel):
    document_id: str
    source: str
    chunk_count: int
    page_count: int
    content_hash: str = ""
    ingestion_timestamp: str = ""


class UploadResponse(BaseModel):
    status: str
    source: str
    document_id: Optional[str] = None
    page_count: Optional[int] = None
    chunks_indexed: int = 0
    reason: Optional[str] = None


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: Optional[str] = None
