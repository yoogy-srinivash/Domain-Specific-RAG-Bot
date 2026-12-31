"""Dense vector retrieval backed by persistent ChromaDB, preserving distances and metadata."""

from __future__ import annotations

from typing import Optional

from app.ingestion.embedder import VectorStoreManager
from app.schemas import RetrievedChunk


def distance_to_similarity(raw_distance: float, space: str = "cosine") -> float:
    """Convert a ChromaDB distance into a continuous, monotonic similarity score in [0, 1].

    Distance semantics in ChromaDB:
    - `cosine`: `d = 1 - cos(u, v)` in [0, 2]; identical vectors have `d = 0`.
      `sim = clamp(1 - d, 0, 1)` is continuous and strictly non-increasing.
    - `l2`: squared Euclidean distance in [0, +inf).
      `sim = 1 / (1 + max(0, d))` is continuous and strictly decreasing.
    - `ip`: inner-product distance `1 - dot(u, v)`.
      `sim = clamp(1 - d, 0, 1)`.
    """
    d = float(raw_distance)
    metric = (space or "cosine").strip().lower()
    if metric == "l2":
        return float(1.0 / (1.0 + max(0.0, d)))
    return float(max(0.0, min(1.0, 1.0 - d)))


class DenseRetriever:
    """Queries ChromaDB and returns structured candidates with vector distances and ranks."""

    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        persist_directory: Optional[str] = None,
    ):
        self.vector_store = vector_store or VectorStoreManager(
            persist_directory=persist_directory
        )

    def _space(self) -> str:
        meta = getattr(self.vector_store.collection, "metadata", None) or {}
        return str(meta.get("hnsw:space") or "cosine").lower()

    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        source_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip():
            return []

        total_count = self.vector_store.count()
        if total_count == 0:
            return []

        k = min(max(1, top_k), total_count)
        query_embedding = self.vector_store.embed_texts([query])[0]
        where_clause = {"source": source_filter} if source_filter else None
        space = self._space()

        res = self.vector_store.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for rank, (cid, content, meta, dist) in enumerate(
            zip(ids, docs, metas, distances), start=1
        ):
            meta = meta or {}
            raw_dist = float(dist)
            sim = distance_to_similarity(raw_dist, space=space)

            page_val = meta.get("page", 1)
            try:
                page_num = int(page_val)
            except (TypeError, ValueError):
                page_num = 1

            results.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id") or cid),
                    document_id=str(meta.get("document_id") or meta.get("source") or "unknown"),
                    content=content or "",
                    source=str(meta.get("source") or "unknown"),
                    page=page_num,
                    section_heading=str(meta.get("section_heading") or ""),
                    dense_score=sim,
                    vector_distance=raw_dist,
                    dense_rank=rank,
                    metadata={**dict(meta), "distance_metric": space},
                )
            )
        return results


# Backward-compatible alias
VectorRetriever = DenseRetriever
