"""Multi-feature evidence assessment and pre-generation refusal gate."""

from __future__ import annotations

import math
import re
from typing import Optional

from app.config import get_settings
from app.schemas import EvidenceAssessment, RefusalReason, RetrievedChunk

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "and", "or", "but", "if", "then", "else", "when", "what", "which", "who",
    "whom", "whose", "where", "why", "how", "do", "does", "did", "can", "could",
    "would", "should", "will", "may", "might", "this", "that", "these", "those",
    "it", "its", "they", "them", "their", "we", "you", "your", "i", "me", "my",
    "about", "tell", "explain", "describe", "give", "show", "define", "list",
}


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9_.-]+", (text or "").lower())
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def _squash_logit(logit: float) -> float:
    """Monotonic squash of a raw reranker logit to (0, 1) ONLY for heuristic combining.

    NOTE: The output is NOT a calibrated probability.
    """
    clamped = max(-15.0, min(15.0, logit))
    return 1.0 / (1.0 + math.exp(-clamped))


class EvidenceAssessor:
    """Assesses retrieval evidence strength before invoking the LLM.

    Combines multiple retrieval signals transparently:
    - Top cross-encoder raw logit (when reranking ran)
    - Top and mean dense similarity
    - Agreement between dense and sparse retrievers
    - Score distribution spread (top vs median)
    - Stopword-filtered query-term evidence coverage

    Without a trained calibrator, outputs are heuristic scores in [0, 1] and
    `is_calibrated_probability` is always False.
    """

    def __init__(
        self,
        min_score: Optional[float] = None,
        min_reranker_logit: Optional[float] = None,
        min_dense_similarity: Optional[float] = None,
        calibrator: object = None,
    ):
        settings = get_settings()
        self.min_score = min_score if min_score is not None else settings.evidence_min_score
        self.min_reranker_logit = (
            min_reranker_logit
            if min_reranker_logit is not None
            else settings.evidence_min_reranker_logit
        )
        self.min_dense_similarity = (
            min_dense_similarity
            if min_dense_similarity is not None
            else settings.evidence_min_dense_similarity
        )
        self.calibrator = calibrator

    def extract_features(self, query: str, chunks: list[RetrievedChunk]) -> dict[str, float]:
        if not chunks:
            return {
                "top_reranker_logit": -10.0,
                "top_reranker_norm": 0.0,
                "top_dense_sim": 0.0,
                "mean_dense_sim": 0.0,
                "retriever_agreement": 0.0,
                "score_spread": 0.0,
                "evidence_coverage": 0.0,
            }

        rerank_scores = [c.reranker_score for c in chunks if c.reranker_score is not None]
        dense_scores = [c.dense_score for c in chunks if c.dense_score is not None]
        bm25_scores = [c.bm25_score for c in chunks if c.bm25_score is not None]

        top_rerank = max(rerank_scores) if rerank_scores else -10.0
        has_rerank = 1.0 if rerank_scores else 0.0
        top_rerank_norm = _squash_logit(top_rerank) if rerank_scores else 0.0

        top_dense = max(dense_scores) if dense_scores else 0.0
        mean_dense = (sum(dense_scores) / len(dense_scores)) if dense_scores else 0.0

        # Agreement: fraction of top-5 chunks retrieved by BOTH dense and BM25
        both = sum(
            1 for c in chunks[:5] if c.dense_rank is not None and c.bm25_rank is not None
        )
        agreement = both / min(5, len(chunks))

        # Score spread relative to pool median
        spread = 0.0
        if len(rerank_scores) >= 2:
            s_sorted = sorted(rerank_scores)
            median = s_sorted[len(s_sorted) // 2]
            spread = max(0.0, min(1.0, (top_rerank - median) / 10.0))
        elif len(dense_scores) >= 2:
            s_sorted = sorted(dense_scores)
            median = s_sorted[len(s_sorted) // 2]
            spread = max(0.0, min(1.0, top_dense - median))

        # Stopword-filtered term coverage
        q_tokens = _content_tokens(query)
        doc_tokens: set[str] = set()
        for c in chunks[:5]:
            doc_tokens.update(_content_tokens(f"{c.section_heading} {c.content}"))
        coverage = (len(q_tokens & doc_tokens) / len(q_tokens)) if q_tokens else 0.0

        return {
            "has_reranker": has_rerank,
            "has_bm25": 1.0 if bm25_scores else 0.0,
            "top_reranker_logit": float(top_rerank),
            "top_reranker_norm": float(top_rerank_norm),
            "top_dense_sim": float(top_dense),
            "mean_dense_sim": float(mean_dense),
            "retriever_agreement": float(agreement),
            "score_spread": float(spread),
            "evidence_coverage": float(coverage),
        }

    def assess(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        total_indexed_chunks: Optional[int] = None,
    ) -> EvidenceAssessment:
        """Evaluate whether retrieved evidence is sufficient to answer the query."""
        if total_indexed_chunks is not None and total_indexed_chunks == 0:
            return EvidenceAssessment(
                sufficient=False,
                evidence_score=0.0,
                is_calibrated_probability=False,
                level="Low",
                refusal_reason="no_documents_indexed",
                features=self.extract_features(query, []),
                explanation="No documents are currently indexed in the knowledge base.",
            )

        if not chunks:
            return EvidenceAssessment(
                sufficient=False,
                evidence_score=0.0,
                is_calibrated_probability=False,
                level="Low",
                refusal_reason="no_relevant_evidence",
                features=self.extract_features(query, []),
                explanation="Retrieval returned zero candidate passages.",
            )

        feats = self.extract_features(query, chunks)

        # Heuristic weighted combination (transparent baseline)
        if feats["has_reranker"] > 0:
            if feats["has_bm25"] > 0:
                score = (
                    0.40 * feats["top_reranker_norm"]
                    + 0.25 * feats["top_dense_sim"]
                    + 0.20 * feats["evidence_coverage"]
                    + 0.10 * feats["retriever_agreement"]
                    + 0.05 * feats["score_spread"]
                )
            else:
                score = (
                    0.45 * feats["top_reranker_norm"]
                    + 0.30 * feats["top_dense_sim"]
                    + 0.20 * feats["evidence_coverage"]
                    + 0.05 * feats["score_spread"]
                )
        elif feats["top_dense_sim"] > 0:
            score = (
                0.55 * feats["top_dense_sim"]
                + 0.30 * feats["evidence_coverage"]
                + 0.15 * feats["retriever_agreement"]
            )
        else:
            # BM25-only fallback
            score = 0.70 * feats["evidence_coverage"] + 0.30 * feats["score_spread"]

        score = max(0.0, min(1.0, score))
        is_calibrated = False

        # Optional lightweight calibrated classifier (when fitted on labeled dev data)
        if self.calibrator is not None and hasattr(self.calibrator, "predict_proba"):
            vector = [[
                feats["top_reranker_logit"],
                feats["top_dense_sim"],
                feats["mean_dense_sim"],
                feats["retriever_agreement"],
                feats["score_spread"],
                feats["evidence_coverage"],
            ]]
            score = float(self.calibrator.predict_proba(vector)[0][1])
            is_calibrated = True

        # Determine sufficiency with explicit guardrails
        refusal_reason: RefusalReason = "none"
        sufficient = True
        explanation = "Evidence meets heuristic thresholds."

        if feats["has_reranker"] > 0 and feats["top_reranker_logit"] < self.min_reranker_logit:
            sufficient = False
            refusal_reason = "insufficient_evidence"
            explanation = (
                f"Top cross-encoder logit ({feats['top_reranker_logit']:.2f}) is below "
                f"threshold ({self.min_reranker_logit:.2f})."
            )
        elif feats["top_dense_sim"] > 0 and feats["top_dense_sim"] < self.min_dense_similarity and feats["evidence_coverage"] < 0.25:
            sufficient = False
            refusal_reason = "insufficient_evidence"
            explanation = (
                f"Top dense similarity ({feats['top_dense_sim']:.2f}) and term coverage "
                f"({feats['evidence_coverage']:.2f}) are both low."
            )
        elif score < self.min_score:
            sufficient = False
            refusal_reason = "insufficient_evidence"
            explanation = (
                f"Heuristic evidence score ({score:.2f}) is below threshold ({self.min_score:.2f})."
            )

        if score >= 0.65 and sufficient:
            level = "High"
        elif score >= self.min_score and sufficient:
            level = "Medium"
        else:
            level = "Low"

        return EvidenceAssessment(
            sufficient=sufficient,
            evidence_score=score,
            is_calibrated_probability=is_calibrated,
            level=level,
            refusal_reason=refusal_reason,
            features=feats,
            explanation=explanation,
        )


# Backward-compatible wrapper preserving old import path
class ConfidenceScorer(EvidenceAssessor):
    """Legacy-compatible alias wrapping EvidenceAssessor."""

    def __init__(self, similarity_threshold: float = 0.35):
        super().__init__(min_score=similarity_threshold)

    def compute_confidence(self, query: str, documents: list[RetrievedChunk]) -> tuple[str, float]:
        result = self.assess(query, documents)
        return result.level, result.evidence_score
