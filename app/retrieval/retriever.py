"""Dense vector retrieval backed by persistent ChromaDB, preserving distances and metadata."""

from __future__ import annotations

from typing import Optional

from app.ingestion.embedder import VectorStoreManager
from app.schemas import RetrievedChunk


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
            # Cosine distance is in [0, 2]; convert to bounded similarity in [0, 1]
            # (For legacy L2 collections, 1 / (1 + dist) also stays in (0, 1].)
            if raw_dist <= 1.0:
                sim = max(0.0, min(1.0, 1.0 - raw_dist))
            else:
                sim = max(0.0, min(1.0, 1.0 / (1.0 + raw_dist)))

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
                    metadata=dict(meta),
                )
            )
        return results


# Backward-compatible alias
VectorRetriever = DenseRetriever
