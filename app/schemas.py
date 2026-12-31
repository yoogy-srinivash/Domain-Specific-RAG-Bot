"""Shared data models for ingestion, retrieval, evidence gating, and verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

RefusalReason = Literal[
    "none",
    "no_documents_indexed",
    "no_relevant_evidence",
    "insufficient_evidence",
    "unsupported_claims",
    "model_inference_failure",
]

VerificationStatus = Literal[
    "verified",
    "partially_supported",
    "unsupported",
    "unverified",
    "abstained",
]


@dataclass
class DocumentChunk:
    """A single chunk with stable identifiers and traceability metadata."""

    chunk_id: str
    document_id: str
    content: str
    source: str
    page: int = 1
    section_heading: str = ""
    content_hash: str = ""
    ingestion_timestamp: str = ""
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source": self.source,
            "page": self.page,
            "section_heading": self.section_heading,
            "content_hash": self.content_hash,
            "ingestion_timestamp": self.ingestion_timestamp,
        }
        for k, v in self.extra_metadata.items():
            if isinstance(v, (str, int, float, bool)):
                meta[k] = v
        return meta


@dataclass
class RetrievedChunk:
    """Structured retrieval candidate preserving scores and ranks across stages."""

    chunk_id: str
    document_id: str
    content: str
    source: str
    page: int = 1
    section_heading: str = ""
    dense_score: Optional[float] = None       # Cosine/normalized similarity (higher is better)
    vector_distance: Optional[float] = None   # Raw Chroma distance (lower is better)
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    reranker_score: Optional[float] = None    # Raw cross-encoder logit (NOT a probability)
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "content": self.content,
            "source": self.source,
            "page": self.page,
            "section_heading": self.section_heading,
            "dense_score": self.dense_score,
            "vector_distance": self.vector_distance,
            "bm25_score": self.bm25_score,
            "rrf_score": self.rrf_score,
            "reranker_score": self.reranker_score,
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
            "metadata": self.metadata,
        }


@dataclass
class EvidenceAssessment:
    """Output of the pre-generation evidence gate."""

    sufficient: bool
    evidence_score: float
    is_calibrated_probability: bool
    level: Literal["High", "Medium", "Low"]
    refusal_reason: RefusalReason
    features: dict[str, float] = field(default_factory=dict)
    explanation: str = ""
    scoring_method: str = "heuristic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sufficient": self.sufficient,
            "evidence_score": round(self.evidence_score, 4),
            "is_calibrated_probability": self.is_calibrated_probability,
            "scoring_method": self.scoring_method,
            "level": self.level,
            "refusal_reason": self.refusal_reason,
            "features": {k: round(v, 4) for k, v in self.features.items()},
            "explanation": self.explanation,
        }


@dataclass
class ClaimVerification:
    """Verification outcome for a single extracted claim."""

    claim: str
    cited_indices: list[int]
    valid_citations: list[int]
    invalid_citations: list[int]
    supported: bool
    support_method: Literal["nli", "deterministic_overlap", "none"]
    support_score: Optional[float] = None
    supporting_sources: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim,
            "cited_indices": self.cited_indices,
            "valid_citations": self.valid_citations,
            "invalid_citations": self.invalid_citations,
            "supported": self.supported,
            "support_method": self.support_method,
            "support_score": round(self.support_score, 4) if self.support_score is not None else None,
            "supporting_sources": self.supporting_sources,
        }


@dataclass
class VerificationReport:
    """Aggregate citation and claim-level verification output."""

    status: VerificationStatus
    citation_validity_rate: float
    claim_support_rate: float
    unsupported_claim_count: int
    total_claims: int
    used_citation_indices: list[int] = field(default_factory=list)
    claims: list[ClaimVerification] = field(default_factory=list)
    nli_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "citation_validity_rate": round(self.citation_validity_rate, 4),
            "claim_support_rate": round(self.claim_support_rate, 4),
            "unsupported_claim_count": self.unsupported_claim_count,
            "total_claims": self.total_claims,
            "used_citation_indices": self.used_citation_indices,
            "claims": [c.to_dict() for c in self.claims],
            "nli_available": self.nli_available,
        }


@dataclass
class LatencyBreakdown:
    """Per-stage latency measurements in milliseconds."""

    query_rewrite_ms: float = 0.0
    retrieval_ms: float = 0.0
    reranking_ms: float = 0.0
    evidence_gate_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "query_rewrite_ms": round(self.query_rewrite_ms, 2),
            "retrieval_ms": round(self.retrieval_ms, 2),
            "reranking_ms": round(self.reranking_ms, 2),
            "evidence_gate_ms": round(self.evidence_gate_ms, 2),
            "generation_ms": round(self.generation_ms, 2),
            "verification_ms": round(self.verification_ms, 2),
            "total_ms": round(self.total_ms, 2),
        }


@dataclass
class GenerationResult:
    """Structured result returned by AnswerGenerator."""

    query_id: str
    question: str
    rewritten_query: Optional[str]
    answer: str
    references: list[dict[str, Any]]
    evidence: EvidenceAssessment
    verification: VerificationReport
    refusal_reason: RefusalReason
    abstained: bool
    retrieval_mode: str
    model_name: str
    retrieved_chunks: list[RetrievedChunk]
    latency: LatencyBreakdown

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "question": self.question,
            "rewritten_query": self.rewritten_query,
            "answer": self.answer,
            "references": self.references,
            "evidence": self.evidence.to_dict(),
            "verification": self.verification.to_dict(),
            "refusal_reason": self.refusal_reason,
            "abstained": self.abstained,
            "retrieval_mode": self.retrieval_mode,
            "model_name": self.model_name,
            "retrieved_chunks": [c.to_dict() for c in self.retrieved_chunks],
            "latency": self.latency.to_dict(),
        }
