"""SQLAlchemy ORM model for structured RAG query logging."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.logging_db.db import Base


class QueryLog(Base):
    __tablename__ = "rag_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    retrieved_chunk_ids: Mapped[str] = mapped_column(Text, default="")
    retrieval_mode: Mapped[str] = mapped_column(String(32), default="hybrid_rerank")
    evidence_score: Mapped[float] = mapped_column(Float, default=0.0)
    confidence: Mapped[str] = mapped_column(String(20), default="Low")
    citation_status: Mapped[str] = mapped_column(String(32), default="unverified")
    refusal_reason: Mapped[str] = mapped_column(String(64), default="none")
    abstained: Mapped[bool] = mapped_column(Boolean, default=False)
    retrieval_ms: Mapped[float] = mapped_column(Float, default=0.0)
    reranking_ms: Mapped[float] = mapped_column(Float, default=0.0)
    generation_ms: Mapped[float] = mapped_column(Float, default=0.0)
    verification_ms: Mapped[float] = mapped_column(Float, default=0.0)
    total_ms: Mapped[float] = mapped_column(Float, default=0.0)
    model_name: Mapped[str] = mapped_column(String(128), default="phi3:mini")
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "query_id": self.query_id,
            "question": self.question,
            "answer": self.answer,
            "retrieved_chunk_ids": self.retrieved_chunk_ids.split(",") if self.retrieved_chunk_ids else [],
            "retrieval_mode": self.retrieval_mode,
            "evidence_score": round(float(self.evidence_score), 4),
            "confidence": self.confidence,
            "citation_status": self.citation_status,
            "refusal_reason": self.refusal_reason,
            "abstained": bool(self.abstained),
            "latency": {
                "retrieval_ms": round(float(self.retrieval_ms), 2),
                "reranking_ms": round(float(self.reranking_ms), 2),
                "generation_ms": round(float(self.generation_ms), 2),
                "verification_ms": round(float(self.verification_ms), 2),
                "total_ms": round(float(self.total_ms), 2),
            },
            "model_name": self.model_name,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }
