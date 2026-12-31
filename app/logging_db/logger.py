"""Resilient SQLAlchemy query logger with privacy toggle and non-fatal error handling."""

from __future__ import annotations

import uuid
from typing import Any, Optional

from app.config import get_settings
from app.logging_config import get_logger
from app.logging_db.db import get_session_factory, init_db
from app.logging_db.models import QueryLog

logger = get_logger("logging_db.logger")


class QueryLogger:
    """Persists RAG query metadata to SQLite or MySQL without ever crashing generation."""

    def __init__(self, enabled: Optional[bool] = None, database_url: Optional[str] = None):
        settings = get_settings()
        self.enabled = settings.log_queries_to_db if enabled is None else enabled
        self.log_qa_content = settings.log_qa_content
        self.database_url = database_url
        self._db_ready = False
        self.last_error: Optional[str] = None
        if self.enabled:
            self._db_ready = init_db(self.database_url)
            if not self._db_ready:
                self.last_error = "database_init_failed"

    def log(
        self,
        question: str,
        documents: list[Any],
        answer: str,
        confidence: str = "Low",
        *,
        query_id: Optional[str] = None,
        retrieval_mode: str = "hybrid_rerank",
        evidence_score: float = 0.0,
        citation_status: str = "unverified",
        refusal_reason: str = "none",
        abstained: bool = False,
        latency: Optional[dict[str, float]] = None,
        model_name: str = "phi3:mini",
    ) -> bool:
        """Write a query log entry safely. Returns True if persisted, False otherwise."""
        if not self.enabled:
            return False
        if not self._db_ready:
            self._db_ready = init_db(self.database_url)
            if not self._db_ready:
                return False

        lat = latency or {}
        chunk_ids = []
        for doc in documents or []:
            if hasattr(doc, "chunk_id"):
                chunk_ids.append(str(doc.chunk_id))
            elif hasattr(doc, "metadata"):
                chunk_ids.append(str(doc.metadata.get("chunk_id", "N/A")))

        safe_question = question if self.log_qa_content else "[redacted]"
        safe_answer = answer if self.log_qa_content else "[redacted]"

        try:
            session_factory = get_session_factory(self.database_url)
            with session_factory() as session:
                entry = QueryLog(
                    query_id=query_id or str(uuid.uuid4()),
                    question=safe_question,
                    answer=safe_answer,
                    retrieved_chunk_ids=",".join(chunk_ids),
                    retrieval_mode=retrieval_mode,
                    evidence_score=float(evidence_score),
                    confidence=confidence,
                    citation_status=citation_status,
                    refusal_reason=refusal_reason,
                    abstained=bool(abstained),
                    retrieval_ms=float(lat.get("retrieval_ms", 0.0)),
                    reranking_ms=float(lat.get("reranking_ms", 0.0)),
                    generation_ms=float(lat.get("generation_ms", 0.0)),
                    verification_ms=float(lat.get("verification_ms", 0.0)),
                    total_ms=float(lat.get("total_ms", 0.0)),
                    model_name=model_name,
                )
                session.add(entry)
                session.commit()
            self.last_error = None
            return True
        except Exception as exc:
            self.last_error = str(exc)
            logger.warning("Failed to log query to database (continuing safely): %s", exc)
            return False

    def get_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent query log records."""
        if not self.enabled or not self._db_ready:
            return []
        try:
            session_factory = get_session_factory(self.database_url)
            with session_factory() as session:
                rows = (
                    session.query(QueryLog)
                    .order_by(QueryLog.id.desc())
                    .limit(max(1, min(limit, 500)))
                    .all()
                )
                self.last_error = None
                return [row.to_dict() for row in rows]
        except Exception as exc:
            self.last_error = str(exc)
            logger.warning("Failed to read query history: %s", exc)
            return []
