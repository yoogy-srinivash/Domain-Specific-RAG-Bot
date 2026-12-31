"""Grounded answer generator with pre-generation evidence gate, verification, and safe logging."""

from __future__ import annotations

import time
import uuid
from typing import Any, Iterator, Optional

from app.confidence.scorer import EvidenceAssessor
from app.config import get_settings
from app.generation.ollama_llm import OllamaClient, OllamaUnavailableError, load_llm
from app.generation.prompt_builder import build_prompt
from app.logging_config import get_logger
from app.logging_db.logger import QueryLogger
from app.schemas import (
    EvidenceAssessment,
    GenerationResult,
    LatencyBreakdown,
    RefusalReason,
    RetrievedChunk,
    VerificationReport,
)
from app.verification.verifier import CitationVerifier, normalize_inline_citations

logger = get_logger("generation.generator")


class AnswerGenerator:
    """Orchestrates evidence gating, grounded LLM generation, verification, and logging."""

    def __init__(
        self,
        llm: Optional[Any] = None,
        evidence_assessor: Optional[EvidenceAssessor] = None,
        verifier: Optional[CitationVerifier] = None,
        query_logger: Optional[QueryLogger] = None,
    ):
        self.settings = get_settings()
        self.llm = llm or load_llm()
        self.evidence_assessor = evidence_assessor or EvidenceAssessor()
        self.verifier = verifier or CitationVerifier()
        self.logger = query_logger or QueryLogger()

    def _model_name(self) -> str:
        return getattr(self.llm, "model", self.settings.ollama_model)

    def _make_abstain_result(
        self,
        query_id: str,
        question: str,
        evidence: EvidenceAssessment,
        refusal_reason: RefusalReason,
        chunks: list[RetrievedChunk],
        retrieval_mode: str,
        latency: LatencyBreakdown,
        rewritten_query: Optional[str] = None,
        message: Optional[str] = None,
    ) -> GenerationResult:
        text = message or self.settings.refusal_message
        verification = VerificationReport(
            status="abstained",
            citation_validity_rate=0.0,
            claim_support_rate=0.0,
            unsupported_claim_count=0,
            total_claims=0,
            used_citation_indices=[],
            claims=[],
            nli_available=False,
        )
        result = GenerationResult(
            query_id=query_id,
            question=question,
            rewritten_query=rewritten_query,
            answer=text,
            references=[],
            evidence=evidence,
            verification=verification,
            refusal_reason=refusal_reason,
            abstained=True,
            retrieval_mode=retrieval_mode,
            model_name=self._model_name(),
            retrieved_chunks=chunks,
            latency=latency,
        )
        self.logger.log(
            question=question,
            documents=chunks,
            answer=text,
            confidence=evidence.level,
            query_id=query_id,
            retrieval_mode=retrieval_mode,
            evidence_score=evidence.evidence_score,
            citation_status="abstained",
            refusal_reason=refusal_reason,
            abstained=True,
            latency=latency.to_dict(),
            model_name=self._model_name(),
        )
        return result

    def generate_structured(
        self,
        query: str,
        documents: list[RetrievedChunk],
        *,
        retrieval_mode: str = "hybrid_rerank",
        total_indexed_chunks: Optional[int] = None,
        retrieval_ms: float = 0.0,
        reranking_ms: float = 0.0,
        query_rewrite_ms: float = 0.0,
        rewritten_query: Optional[str] = None,
        enable_evidence_gate: Optional[bool] = None,
        enable_verification: Optional[bool] = None,
        model_override: Optional[str] = None,
    ) -> GenerationResult:
        """Execute full grounded generation pipeline and return a structured GenerationResult."""
        t_start = time.perf_counter()
        query_id = str(uuid.uuid4())
        use_gate = (
            self.settings.enable_evidence_gate
            if enable_evidence_gate is None
            else enable_evidence_gate
        )
        use_verify = (
            self.settings.enable_citation_verification
            if enable_verification is None
            else enable_verification
        )
        active_model = model_override or self._model_name()
        latency = LatencyBreakdown(
            query_rewrite_ms=query_rewrite_ms,
            retrieval_ms=retrieval_ms,
            reranking_ms=reranking_ms,
        )

        # 1. Pre-generation evidence gate
        t_gate = time.perf_counter()
        evidence = self.evidence_assessor.assess(
            query=query,
            chunks=documents,
            total_indexed_chunks=total_indexed_chunks,
            retrieval_mode=retrieval_mode,
        )
        latency.evidence_gate_ms = (time.perf_counter() - t_gate) * 1000.0

        if use_gate and not evidence.sufficient:
            latency.total_ms = (time.perf_counter() - t_start) * 1000.0 + retrieval_ms + reranking_ms + query_rewrite_ms
            msg = (
                "No documents are indexed yet. Please upload or ingest documents before asking questions."
                if evidence.refusal_reason == "no_documents_indexed"
                else self.settings.refusal_message
            )
            return self._make_abstain_result(
                query_id=query_id,
                question=query,
                evidence=evidence,
                refusal_reason=evidence.refusal_reason,
                chunks=documents,
                retrieval_mode=retrieval_mode,
                latency=latency,
                rewritten_query=rewritten_query,
                message=msg,
            )

        if not documents:
            latency.total_ms = (time.perf_counter() - t_start) * 1000.0 + retrieval_ms + reranking_ms + query_rewrite_ms
            return self._make_abstain_result(
                query_id=query_id,
                question=query,
                evidence=evidence,
                refusal_reason="no_relevant_evidence",
                chunks=[],
                retrieval_mode=retrieval_mode,
                latency=latency,
                rewritten_query=rewritten_query,
            )

        # 2. Build token-budgeted, injection-hardened prompt
        prompt, included_chunks = build_prompt(query, documents)

        # 3. Local LLM inference with graceful failure handling
        t_gen = time.perf_counter()
        try:
            if isinstance(self.llm, OllamaClient) and model_override:
                raw_answer = self.llm.invoke(prompt, model=model_override)
            else:
                raw_answer = str(self.llm.invoke(prompt))
        except OllamaUnavailableError as exc:
            latency.generation_ms = (time.perf_counter() - t_gen) * 1000.0
            latency.total_ms = (time.perf_counter() - t_start) * 1000.0 + retrieval_ms + reranking_ms + query_rewrite_ms
            logger.error("Model inference unavailable: %s", exc)
            return self._make_abstain_result(
                query_id=query_id,
                question=query,
                evidence=evidence,
                refusal_reason="model_inference_failure",
                chunks=included_chunks,
                retrieval_mode=retrieval_mode,
                latency=latency,
                rewritten_query=rewritten_query,
                message=(
                    f"Local LLM model '{active_model}' is currently unavailable. "
                    "Ensure Ollama is running (`ollama serve`) and the model is pulled."
                ),
            )
        except Exception as exc:
            latency.generation_ms = (time.perf_counter() - t_gen) * 1000.0
            latency.total_ms = (time.perf_counter() - t_start) * 1000.0 + retrieval_ms + reranking_ms + query_rewrite_ms
            logger.error("Unexpected LLM failure: %s", exc)
            return self._make_abstain_result(
                query_id=query_id,
                question=query,
                evidence=evidence,
                refusal_reason="model_inference_failure",
                chunks=included_chunks,
                retrieval_mode=retrieval_mode,
                latency=latency,
                rewritten_query=rewritten_query,
                message="Answer generation failed due to a model inference error.",
            )
        latency.generation_ms = (time.perf_counter() - t_gen) * 1000.0

        clean_answer = normalize_inline_citations(raw_answer.strip())
        refusal_prefixes = (
            "i couldn't find sufficient information",
            "i don't know based on the provided documents",
            "i do not know based on the provided documents",
        )
        if clean_answer.lower().startswith(refusal_prefixes):
            latency.total_ms = (time.perf_counter() - t_start) * 1000.0 + retrieval_ms + reranking_ms + query_rewrite_ms
            return self._make_abstain_result(
                query_id=query_id,
                question=query,
                evidence=evidence,
                refusal_reason="insufficient_evidence",
                chunks=included_chunks,
                retrieval_mode=retrieval_mode,
                latency=latency,
                rewritten_query=rewritten_query,
            )

        # 4. Claim-level citation verification & bounded repair
        t_ver = time.perf_counter()
        if use_verify:
            report = self.verifier.verify(clean_answer, included_chunks)

            # Bounded regeneration attempt if unsupported claims exist
            attempts = 0
            while (
                report.status == "unsupported"
                and attempts < self.settings.max_regeneration_attempts
            ):
                attempts += 1
                repair_prompt, included_chunks = build_prompt(
                    query, included_chunks, strict_repair=True
                )
                try:
                    if isinstance(self.llm, OllamaClient) and model_override:
                        repaired = self.llm.invoke(repair_prompt, model=model_override)
                    else:
                        repaired = str(self.llm.invoke(repair_prompt))
                    repaired = normalize_inline_citations(repaired.strip())
                    if repaired.lower().startswith(refusal_prefixes):
                        latency.verification_ms = (time.perf_counter() - t_ver) * 1000.0
                        latency.total_ms = (time.perf_counter() - t_start) * 1000.0 + retrieval_ms + reranking_ms + query_rewrite_ms
                        return self._make_abstain_result(
                            query_id=query_id,
                            question=query,
                            evidence=evidence,
                            refusal_reason="unsupported_claims",
                            chunks=included_chunks,
                            retrieval_mode=retrieval_mode,
                            latency=latency,
                            rewritten_query=rewritten_query,
                        )
                    clean_answer = repaired
                    report = self.verifier.verify(clean_answer, included_chunks)
                except Exception:
                    break

            # If still completely unsupported after repair, abstain safely
            if report.status == "unsupported":
                latency.verification_ms = (time.perf_counter() - t_ver) * 1000.0
                latency.total_ms = (time.perf_counter() - t_start) * 1000.0 + retrieval_ms + reranking_ms + query_rewrite_ms
                return self._make_abstain_result(
                    query_id=query_id,
                    question=query,
                    evidence=evidence,
                    refusal_reason="unsupported_claims",
                    chunks=included_chunks,
                    retrieval_mode=retrieval_mode,
                    latency=latency,
                    rewritten_query=rewritten_query,
                )

            references = self.verifier.build_used_references(
                included_chunks, report.used_citation_indices
            )
        else:
            report = VerificationReport(
                status="unverified",
                citation_validity_rate=0.0,
                claim_support_rate=0.0,
                unsupported_claim_count=0,
                total_claims=0,
                used_citation_indices=[],
                claims=[],
                nli_available=False,
            )
            references = self.verifier.build_used_references(
                included_chunks, list(range(1, len(included_chunks) + 1))
            )

        latency.verification_ms = (time.perf_counter() - t_ver) * 1000.0
        latency.total_ms = (time.perf_counter() - t_start) * 1000.0 + retrieval_ms + reranking_ms + query_rewrite_ms

        self.logger.log(
            question=query,
            documents=included_chunks,
            answer=clean_answer,
            confidence=evidence.level,
            query_id=query_id,
            retrieval_mode=retrieval_mode,
            evidence_score=evidence.evidence_score,
            citation_status=report.status,
            refusal_reason="none",
            abstained=False,
            latency=latency.to_dict(),
            model_name=active_model,
        )

        return GenerationResult(
            query_id=query_id,
            question=query,
            rewritten_query=rewritten_query,
            answer=clean_answer,
            references=references,
            evidence=evidence,
            verification=report,
            refusal_reason="none",
            abstained=False,
            retrieval_mode=retrieval_mode,
            model_name=active_model,
            retrieved_chunks=included_chunks,
            latency=latency,
        )

    def stream_tokens(
        self,
        query: str,
        documents: list[RetrievedChunk],
        model_override: Optional[str] = None,
    ) -> tuple[Iterator[str], list[RetrievedChunk]]:
        """Return token iterator and the exact context chunks included in the prompt."""
        prompt, included = build_prompt(query, documents)
        if hasattr(self.llm, "stream"):
            return self.llm.stream(prompt, model=model_override), included
        return iter([str(self.llm.invoke(prompt))]), included

    def generate(self, query: str, documents: list[RetrievedChunk]) -> str:
        """Backward-compatible string interface used by Gradio/CLI."""
        result = self.generate_structured(query, documents)
        parts = [result.answer]
        if result.references:
            parts.append("\nReferences:")
            for ref in result.references:
                parts.append(f"[{ref['index']}] {ref['source']} — Page {ref['page']}")
        label = "Calibrated Prob" if result.evidence.is_calibrated_probability else "Heuristic Evidence"
        parts.append(
            f"\n{label}: {result.evidence.level} ({result.evidence.evidence_score:.2f}) "
            f"| Verification: {result.verification.status}"
        )
        return "\n".join(parts)
