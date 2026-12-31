"""Service layer coordinating ingestion, hybrid retrieval, generation, and metrics."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator, Optional

from app.api.schemas import QueryRequest
from app.confidence.scorer import EvidenceAssessor
from app.config import get_settings
from app.generation.generator import AnswerGenerator
from app.generation.ollama_llm import OllamaClient, OllamaUnavailableError
from app.ingestion.embedder import VectorStoreManager
from app.ingestion.pipeline import IngestionPipeline
from app.logging_db.logger import QueryLogger
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.query_processor import QueryProcessor
from app.retrieval.retrieval_pipeline import RetrievalPipeline
from app.schemas import GenerationResult


class RAGService:
    """Singleton-style coordinator loaded once during FastAPI lifespan."""

    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        retrieval_pipeline: Optional[RetrievalPipeline] = None,
        generator: Optional[AnswerGenerator] = None,
        ingestion_pipeline: Optional[IngestionPipeline] = None,
        query_logger: Optional[QueryLogger] = None,
        ollama_client: Optional[OllamaClient] = None,
    ):
        self.settings = get_settings()
        user_paths = self.settings.resolve_storage_paths("user")
        self.vector_store = (
            vector_store
            if vector_store is not None
            else VectorStoreManager(
                persist_directory=user_paths["chroma_dir"],
                collection_name=str(user_paths["collection_name"]),
            )
        )
        self.bm25 = BM25Retriever(index_path=user_paths["bm25_path"])
        self.retrieval = (
            retrieval_pipeline
            if retrieval_pipeline is not None
            else RetrievalPipeline(
                vector_store=self.vector_store,
                bm25_retriever=self.bm25,
                auto_sync_bm25=False,
            )
        )
        self.ollama = ollama_client or OllamaClient()
        self.query_logger = query_logger or QueryLogger()
        self.generator = generator or AnswerGenerator(
            llm=self.ollama,
            evidence_assessor=EvidenceAssessor(),
            query_logger=self.query_logger,
        )
        self.ingestion = ingestion_pipeline or IngestionPipeline(
            vector_store=self.vector_store,
            bm25_retriever=self.bm25,
            data_dir=user_paths["data_dir"],
            scope="user",
        )
        self.query_processor = QueryProcessor(
            llm=self.ollama,
            enabled=self.settings.enable_query_rewriting,
        )

    def answer_query(self, req: QueryRequest) -> GenerationResult:
        t_rw = time.perf_counter()
        effective_query, rewritten = self.query_processor.process(req.question, req.history)
        rewrite_ms = (time.perf_counter() - t_rw) * 1000.0 if rewritten else 0.0

        mode = req.retrieval_mode or self.settings.retrieval_mode
        total_indexed = self.vector_store.count()

        chunks, ret_ms, rr_ms = self.retrieval.run_with_timings(
            query=effective_query,
            mode=mode,
            dense_top_k=req.dense_top_k,
            bm25_top_k=req.bm25_top_k,
            rrf_k=req.rrf_k,
            rerank_candidates=req.rerank_candidates,
            final_top_k=req.final_top_k,
            source_filter=req.source_filter,
        )

        return self.generator.generate_structured(
            query=req.question,
            documents=chunks,
            retrieval_mode=mode,
            total_indexed_chunks=total_indexed,
            retrieval_ms=ret_ms,
            reranking_ms=rr_ms,
            query_rewrite_ms=rewrite_ms,
            rewritten_query=rewritten,
            enable_evidence_gate=req.enable_evidence_gate,
            enable_verification=req.enable_verification,
            model_override=req.model,
        )

    def stream_query(self, req: QueryRequest) -> Iterator[str]:
        """Yield SSE-formatted JSON events with evidence and citation policy parity with answer_query.

        Intentional difference vs ``answer_query``: when claim verification marks a streamed
        answer as ``unsupported``, ``stream_query`` immediately replaces it with the structured
        refusal in the ``done`` event rather than triggering a second LLM repair regeneration,
        avoiding jarring token resets on live SSE streams.
        """
        t_rw = time.perf_counter()
        effective_query, rewritten = self.query_processor.process(req.question, req.history)
        rewrite_ms = (time.perf_counter() - t_rw) * 1000.0 if rewritten else 0.0

        mode = req.retrieval_mode or self.settings.retrieval_mode
        total_indexed = self.vector_store.count()
        chunks, ret_ms, rr_ms = self.retrieval.run_with_timings(
            query=effective_query,
            mode=mode,
            dense_top_k=req.dense_top_k,
            bm25_top_k=req.bm25_top_k,
            rrf_k=req.rrf_k,
            rerank_candidates=req.rerank_candidates,
            final_top_k=req.final_top_k,
            source_filter=req.source_filter,
        )

        evidence = self.generator.evidence_assessor.assess(
            req.question,
            chunks,
            total_indexed_chunks=total_indexed,
            retrieval_mode=mode,
        )
        use_gate = (
            self.settings.enable_evidence_gate
            if req.enable_evidence_gate is None
            else req.enable_evidence_gate
        )
        use_verify = (
            self.settings.enable_citation_verification
            if req.enable_verification is None
            else req.enable_verification
        )

        if use_gate and not evidence.sufficient:
            msg = (
                "No documents are indexed yet. Please upload or ingest documents."
                if evidence.refusal_reason == "no_documents_indexed"
                else self.settings.refusal_message
            )
            yield f"data: {json.dumps({'type': 'token', 'content': msg})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'final_answer': msg, 'abstained': True, 'refusal_reason': evidence.refusal_reason, 'evidence': evidence.to_dict(), 'references': [], 'retrieved_chunks': [c.to_dict() for c in chunks], 'latency': {'query_rewrite_ms': round(rewrite_ms, 2), 'retrieval_ms': round(ret_ms, 2), 'reranking_ms': round(rr_ms, 2), 'total_ms': round(rewrite_ms + ret_ms + rr_ms, 2)}})}\n\n"
            return

        collected: list[str] = []
        included = chunks
        t_gen = time.perf_counter()
        try:
            token_iter, included = self.generator.stream_tokens(
                req.question, chunks, model_override=req.model
            )
            for token in token_iter:
                collected.append(token)
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        except OllamaUnavailableError as exc:
            err = f"Local LLM unavailable: {exc}"
            yield f"data: {json.dumps({'type': 'token', 'content': err})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'final_answer': err, 'abstained': True, 'refusal_reason': 'model_inference_failure', 'evidence': evidence.to_dict(), 'references': []})}\n\n"
            return

        gen_ms = (time.perf_counter() - t_gen) * 1000.0
        from app.schemas import VerificationReport
        from app.verification.verifier import normalize_inline_citations

        raw_answer = "".join(collected).strip()
        full_answer = normalize_inline_citations(raw_answer)

        # Check model self-refusal
        refusal_prefixes = (
            "i couldn't find sufficient information",
            "i don't know based on the provided documents",
            "i do not know based on the provided documents",
        )
        if full_answer.lower().startswith(refusal_prefixes):
            tot_ms = rewrite_ms + ret_ms + rr_ms + gen_ms
            msg = self.settings.refusal_message
            self.query_logger.log(
                question=req.question, documents=included, answer=msg,
                confidence=evidence.level, retrieval_mode=mode,
                evidence_score=evidence.evidence_score, citation_status="abstained",
                refusal_reason="insufficient_evidence", abstained=True,
                latency={"query_rewrite_ms": rewrite_ms, "retrieval_ms": ret_ms, "reranking_ms": rr_ms, "generation_ms": gen_ms, "total_ms": tot_ms},
                model_name=req.model or self.settings.ollama_model,
            )
            yield f"data: {json.dumps({'type': 'done', 'final_answer': msg, 'abstained': True, 'refusal_reason': 'insufficient_evidence', 'evidence': evidence.to_dict(), 'references': [], 'retrieved_chunks': [c.to_dict() for c in included], 'latency': {'query_rewrite_ms': round(rewrite_ms, 2), 'retrieval_ms': round(ret_ms, 2), 'reranking_ms': round(rr_ms, 2), 'generation_ms': round(gen_ms, 2), 'total_ms': round(tot_ms, 2)}})}\n\n"
            return

        t_ver = time.perf_counter()
        abstained = False
        refusal_reason = "none"
        if use_verify:
            report = self.generator.verifier.verify(full_answer, included)
            # Never present completely unsupported answers as verified (AUD-02)
            if report.status == "unsupported":
                abstained = True
                refusal_reason = "unsupported_claims"
                full_answer = self.settings.refusal_message
                refs = []
            else:
                refs = self.generator.verifier.build_used_references(
                    included, report.used_citation_indices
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
            refs = self.generator.verifier.build_used_references(
                included, list(range(1, len(included) + 1))
            )
        ver_ms = (time.perf_counter() - t_ver) * 1000.0
        tot_ms = rewrite_ms + ret_ms + rr_ms + gen_ms + ver_ms

        self.query_logger.log(
            question=req.question,
            documents=included,
            answer=full_answer,
            confidence=evidence.level,
            retrieval_mode=mode,
            evidence_score=evidence.evidence_score,
            citation_status="abstained" if abstained else report.status,
            refusal_reason=refusal_reason,
            abstained=abstained,
            latency={
                "query_rewrite_ms": rewrite_ms,
                "retrieval_ms": ret_ms,
                "reranking_ms": rr_ms,
                "generation_ms": gen_ms,
                "verification_ms": ver_ms,
                "total_ms": tot_ms,
            },
            model_name=req.model or self.settings.ollama_model,
        )

        yield f"data: {json.dumps({'type': 'done', 'final_answer': full_answer, 'abstained': abstained, 'refusal_reason': refusal_reason, 'evidence': evidence.to_dict(), 'verification': report.to_dict(), 'references': refs, 'retrieved_chunks': [c.to_dict() for c in included], 'latency': {'query_rewrite_ms': round(rewrite_ms, 2), 'retrieval_ms': round(ret_ms, 2), 'reranking_ms': round(rr_ms, 2), 'generation_ms': round(gen_ms, 2), 'verification_ms': round(ver_ms, 2), 'total_ms': round(tot_ms, 2)}})}\n\n"

    def health_status(self) -> dict[str, Any]:
        ollama_ok = self.ollama.is_available()
        models = self.ollama.list_models() if ollama_ok else []
        consistency = self.ingestion.check_consistency()
        return {
            "status": "ok",
            "version": self.settings.app_version,
            "device": self.settings.resolve_device(),
            "ollama_available": ollama_ok,
            "installed_models": models,
            "default_model": self.settings.ollama_model,
            "embedding_model": self.settings.embedding_model_name,
            "reranker_model": self.settings.reranker_model_name,
            "database_enabled": self.query_logger.enabled,
            "index": consistency,
            "config": {
                "retrieval_mode": self.settings.retrieval_mode,
                "dense_top_k": self.settings.dense_top_k,
                "bm25_top_k": self.settings.bm25_top_k,
                "rrf_k": self.settings.rrf_k,
                "rerank_candidates": self.settings.rerank_candidates,
                "final_top_k": self.settings.final_top_k,
                "evidence_min_score": self.settings.evidence_min_score,
                "enable_evidence_gate": self.settings.enable_evidence_gate,
                "enable_citation_verification": self.settings.enable_citation_verification,
            },
        }

    def get_metrics(self) -> dict[str, Any]:
        """Serve current benchmark artifacts (preferring v2 over historical v1; AUD-05)."""
        bench_dir = Path(self.settings.benchmark_dir)
        v2_opt = bench_dir / "results_v2" / "retrieval_optimization.json"
        v2_cal = bench_dir / "results_v2" / "evidence_calibration.json"
        v1_results = bench_dir / "results" / "ablation_results.json"
        v1_errors = bench_dir / "results" / "per_question_errors.json"

        ablation = json.loads(v1_results.read_text(encoding="utf-8")) if v1_results.exists() else None
        errors = json.loads(v1_errors.read_text(encoding="utf-8"))[:100] if v1_errors.exists() else []
        v2_optimization = json.loads(v2_opt.read_text(encoding="utf-8")) if v2_opt.exists() else None
        v2_calibration = json.loads(v2_cal.read_text(encoding="utf-8")) if v2_cal.exists() else None

        active_version = "benchmark_v2" if (v2_optimization or v2_calibration) else "benchmark_v1"
        return {
            "available": bool(ablation or v2_optimization or v2_calibration),
            "active_version": active_version,
            "v2_optimization": v2_optimization,
            "v2_calibration": v2_calibration,
            "ablation": ablation,
            "errors": errors,
        }
