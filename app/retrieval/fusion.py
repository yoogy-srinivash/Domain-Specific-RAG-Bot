"""Reciprocal Rank Fusion (RRF) with optional weighting for dense and sparse rankings."""

from __future__ import annotations

from app.schemas import RetrievedChunk


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    sparse_results: list[RetrievedChunk],
    rrf_k: int = 60,
    top_n: int = 15,
    w_dense: float = 1.0,
    w_bm25: float = 1.0,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse rankings using Weighted Reciprocal Rank Fusion.

    Formula:
        RRF(d) = w_dense / (rrf_k + rank_dense(d)) + w_bm25 / (rrf_k + rank_bm25(d))

    Deduplicates candidates by stable `chunk_id` while preserving each
    candidate's original dense/sparse scores and 1-based ranks.
    """
    if not dense_results and not sparse_results:
        return []

    k = max(1, int(rrf_k))
    fused: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for default_rank, candidate in enumerate(dense_results, start=1):
        rank = candidate.dense_rank if candidate.dense_rank is not None else default_rank
        cid = candidate.chunk_id
        scores[cid] = scores.get(cid, 0.0) + (w_dense / (k + rank))
        if cid not in fused:
            fused[cid] = RetrievedChunk(
                chunk_id=candidate.chunk_id,
                document_id=candidate.document_id,
                content=candidate.content,
                source=candidate.source,
                page=candidate.page,
                section_heading=candidate.section_heading,
                dense_score=candidate.dense_score,
                vector_distance=candidate.vector_distance,
                bm25_score=candidate.bm25_score,
                dense_rank=rank,
                bm25_rank=candidate.bm25_rank,
                metadata=dict(candidate.metadata),
            )
        else:
            existing = fused[cid]
            existing.dense_score = candidate.dense_score
            existing.vector_distance = candidate.vector_distance
            existing.dense_rank = rank

    for default_rank, candidate in enumerate(sparse_results, start=1):
        rank = candidate.bm25_rank if candidate.bm25_rank is not None else default_rank
        cid = candidate.chunk_id
        scores[cid] = scores.get(cid, 0.0) + (w_bm25 / (k + rank))
        if cid not in fused:
            fused[cid] = RetrievedChunk(
                chunk_id=candidate.chunk_id,
                document_id=candidate.document_id,
                content=candidate.content,
                source=candidate.source,
                page=candidate.page,
                section_heading=candidate.section_heading,
                dense_score=candidate.dense_score,
                vector_distance=candidate.vector_distance,
                bm25_score=candidate.bm25_score,
                dense_rank=candidate.dense_rank,
                bm25_rank=rank,
                metadata=dict(candidate.metadata),
            )
        else:
            existing = fused[cid]
            existing.bm25_score = candidate.bm25_score
            existing.bm25_rank = rank

    for cid, chunk in fused.items():
        chunk.rrf_score = scores[cid]

    ranked = sorted(
        fused.values(),
        key=lambda c: (
            c.rrf_score or 0.0,
            c.dense_score or 0.0,
            c.bm25_score or 0.0,
        ),
        reverse=True,
    )
    return ranked[:top_n]
