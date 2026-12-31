"""Unified retrieval pipeline supporting dense, BM25, hybrid (RRF), and cross-encoder reranking."""

from __future__ import annotations

import time
from typing import Optional

from app.config import RetrievalMode, get_settings
from app.ingestion.embedder import VectorStoreManager
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.retriever import DenseRetriever
from app.schemas import RetrievedChunk

VALID_MODES: tuple[RetrievalMode, ...] = (
    "dense",
    "bm25",
    "dense_rerank",
    "hybrid",
    "hybrid_rerank",
)


class RetrievalPipeline:
    """Orchestrates dense, sparse, RRF fusion, and cross-encoder reranking modes."""

    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        dense_retriever: Optional[DenseRetriever] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        auto_sync_bm25: bool = True,
    ):
        self.settings = get_settings()
        self.vector_store = (
            vector_store
            if vector_store is not None
            else (
                dense_retriever.vector_store
                if dense_retriever is not None
                else VectorStoreManager()
            )
        )
        self.dense_retriever = (
            dense_retriever
            if dense_retriever is not None
            else DenseRetriever(vector_store=self.vector_store)
        )
        self.bm25_retriever = (
            bm25_retriever
            if bm25_retriever is not None
            else BM25Retriever(index_path=self.settings.user_bm25_index_path)
        )
        self.reranker = reranker or CrossEncoderReranker()

        if auto_sync_bm25 and len(self.bm25_retriever) == 0 and self.vector_store.count() > 0:
            self.sync_bm25()

    @classmethod
    def for_benchmark(cls, auto_sync_bm25: bool = True) -> "RetrievalPipeline":
        """Create a RetrievalPipeline strictly isolated to benchmark ChromaDB & BM25 storage."""
        settings = get_settings()
        return cls(
            vector_store=VectorStoreManager.for_benchmark(),
            bm25_retriever=BM25Retriever(index_path=settings.benchmark_bm25_index_path),
            auto_sync_bm25=auto_sync_bm25,
        )

    def sync_bm25(self) -> int:
        """Keep sparse BM25 index synchronized with ChromaDB."""
        chunks = self.vector_store.get_all_chunks()
        self.bm25_retriever.build_index(chunks)
        if self.bm25_retriever.index_path:
            self.bm25_retriever.save()
        return len(chunks)

    def run_with_timings(
        self,
        query: str,
        mode: Optional[RetrievalMode] = None,
        dense_top_k: Optional[int] = None,
        bm25_top_k: Optional[int] = None,
        rrf_k: Optional[int] = None,
        rerank_candidates: Optional[int] = None,
        final_top_k: Optional[int] = None,
        source_filter: Optional[str] = None,
    ) -> tuple[list[RetrievedChunk], float, float]:
        """Execute retrieval and return `(chunks, retrieval_ms, reranking_ms)`."""
        active_mode = mode or self.settings.retrieval_mode
        if active_mode not in VALID_MODES:
            raise ValueError(f"Unsupported retrieval mode '{active_mode}'. Choose from {VALID_MODES}.")

        d_k = dense_top_k if dense_top_k is not None else self.settings.dense_top_k
        b_k = bm25_top_k if bm25_top_k is not None else self.settings.bm25_top_k
        k_rrf = rrf_k if rrf_k is not None else self.settings.rrf_k
        r_cand = rerank_candidates if rerank_candidates is not None else self.settings.rerank_candidates
        top_n = final_top_k if final_top_k is not None else self.settings.final_top_k

        t0 = time.perf_counter()
        if active_mode == "dense":
            candidates = self.dense_retriever.retrieve(query, top_k=top_n, source_filter=source_filter)
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
            return candidates, retrieval_ms, 0.0

        if active_mode == "bm25":
            candidates = self.bm25_retriever.retrieve(query, top_k=top_n, source_filter=source_filter)
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
            return candidates, retrieval_ms, 0.0

        if active_mode == "dense_rerank":
            pool = self.dense_retriever.retrieve(query, top_k=max(r_cand, top_n), source_filter=source_filter)
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            reranked = self.reranker.rerank(query, pool[:r_cand], top_n=top_n)
            reranking_ms = (time.perf_counter() - t1) * 1000.0
            return reranked, retrieval_ms, reranking_ms

        # Hybrid modes: dense + BM25 + RRF
        dense_res = self.dense_retriever.retrieve(query, top_k=d_k, source_filter=source_filter)
        sparse_res = self.bm25_retriever.retrieve(query, top_k=b_k, source_filter=source_filter)
        pool_size = r_cand if active_mode == "hybrid_rerank" else top_n
        fused = reciprocal_rank_fusion(dense_res, sparse_res, rrf_k=k_rrf, top_n=pool_size)
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        if active_mode == "hybrid":
            return fused[:top_n], retrieval_ms, 0.0

        # hybrid_rerank
        t1 = time.perf_counter()
        reranked = self.reranker.rerank(query, fused, top_n=top_n)
        reranking_ms = (time.perf_counter() - t1) * 1000.0
        return reranked, retrieval_ms, reranking_ms

    def run(
        self,
        query: str,
        mode: Optional[RetrievalMode] = None,
        final_top_k: Optional[int] = None,
        source_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        chunks, _, _ = self.run_with_timings(
            query=query,
            mode=mode,
            final_top_k=final_top_k,
            source_filter=source_filter,
        )
        return chunks
