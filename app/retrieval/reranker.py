"""Cross-encoder reranker with batched inference, raw logit preservation, and deduplication."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Optional

from app.config import get_settings
from app.logging_config import get_logger
from app.schemas import RetrievedChunk

logger = get_logger("retrieval.reranker")


def _normalized_fingerprint(text: str) -> str:
    """Normalized text fingerprint for deduplicating near-identical passages."""
    cleaned = re.sub(r"\s+", " ", (text or "").lower()).strip()
    return hashlib.sha256(cleaned.encode("utf-8", errors="ignore")).hexdigest()[:16]


class CrossEncoderReranker:
    """Reranks retrieval candidates using a CrossEncoder while preserving raw relevance logits.

    Note: Cross-encoder outputs (e.g., `ms-marco-MiniLM-L-6-v2`) are uncalibrated
    raw logits and MUST NOT be interpreted as probabilities.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        batch_size: Optional[int] = None,
        device: Optional[str] = None,
        model: Any = None,
    ):
        settings = get_settings()
        self.model_name = model_name or settings.reranker_model_name
        self.batch_size = batch_size or settings.reranker_batch_size
        self.device = device or settings.resolve_device()
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info(
                "Loading CrossEncoder '%s' on device '%s'",
                self.model_name,
                self.device,
            )
            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int = 5,
        deduplicate: bool = True,
    ) -> list[RetrievedChunk]:
        """Score, deduplicate, and return top_n candidates with raw logits intact."""
        if not query or not candidates:
            return []

        unique_candidates: list[RetrievedChunk] = []
        if deduplicate:
            seen_ids: set[str] = set()
            seen_fps: set[str] = set()
            for cand in candidates:
                fp = _normalized_fingerprint(cand.content)
                if cand.chunk_id in seen_ids or fp in seen_fps:
                    continue
                seen_ids.add(cand.chunk_id)
                seen_fps.add(fp)
                unique_candidates.append(cand)
        else:
            unique_candidates = list(candidates)

        if not unique_candidates:
            return []

        pairs = [(query, c.content) for c in unique_candidates]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        scored: list[RetrievedChunk] = []
        for cand, raw_score in zip(unique_candidates, scores):
            cand.reranker_score = float(raw_score)
            scored.append(cand)

        scored.sort(key=lambda c: c.reranker_score if c.reranker_score is not None else float("-inf"), reverse=True)
        return scored[: max(1, top_n)]
