"""Persistent ChromaDB vector store management with deduplication, deletion, and incremental upsert."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from app.config import get_settings
from app.logging_config import get_logger
from app.schemas import DocumentChunk

logger = get_logger("ingestion.embedder")


class VectorStoreManager:
    """Manages a persistent ChromaDB collection with stable chunk IDs and model reuse."""

    def __init__(
        self,
        persist_directory: Optional[str | Path] = None,
        collection_name: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
        device: Optional[str] = None,
        embedding_model: Any = None,
    ):
        settings = get_settings()
        self.persist_directory = str(persist_directory or settings.user_chroma_dir)
        self.collection_name = collection_name or settings.user_chroma_collection
        self.embedding_model_name = embedding_model_name or settings.embedding_model_name
        self.device = device or settings.resolve_device()
        self._embedding_model = embedding_model

        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @classmethod
    def for_benchmark(cls, embedding_model: Any = None) -> "VectorStoreManager":
        """Create a VectorStoreManager strictly isolated to benchmark storage."""
        settings = get_settings()
        return cls(
            persist_directory=settings.benchmark_chroma_dir,
            collection_name=settings.benchmark_chroma_collection,
            embedding_model=embedding_model,
        )

    def get_document_sources(self, identifier: str) -> list[str]:
        """Resolve all unique source filenames matching a document_id or source name."""
        all_items = self.collection.get(include=["metadatas"])
        sources: set[str] = set()
        for meta in all_items.get("metadatas", []):
            meta = meta or {}
            if meta.get("document_id") == identifier or meta.get("source") == identifier:
                src = meta.get("source")
                if src:
                    sources.add(str(src))
        return sorted(sources)

    @property
    def embedding_model(self) -> SentenceTransformer:
        if self._embedding_model is None:
            logger.info(
                "Loading embedding model '%s' on device '%s'",
                self.embedding_model_name,
                self.device,
            )
            self._embedding_model = SentenceTransformer(
                self.embedding_model_name,
                device=self.device,
            )
        return self._embedding_model

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Encode texts into normalized embeddings."""
        if not texts:
            return []
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in embeddings]

    def has_content_hash(self, content_hash: str) -> bool:
        """Check whether any chunk from a document with this content hash is already indexed."""
        if not content_hash:
            return False
        try:
            res = self.collection.get(
                where={"content_hash": content_hash},
                limit=1,
                include=[],
            )
            return bool(res.get("ids"))
        except Exception:
            return False

    def upsert_chunks(self, chunks: list[DocumentChunk], batch_size: int = 64) -> int:
        """Idempotently insert or update chunks in ChromaDB."""
        if not chunks:
            return 0

        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [c.chunk_id for c in batch]
            texts = [c.content for c in batch]
            metadatas = [c.to_metadata() for c in batch]
            embeddings = self.embed_texts(texts)

            self.collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=embeddings,
            )
            total += len(batch)

        logger.info("Upserted %d chunks into collection '%s'", total, self.collection_name)
        return total

    def delete_document(self, identifier: str) -> int:
        """Delete all chunks matching a document_id or source filename."""
        all_items = self.collection.get(include=["metadatas"])
        ids_to_delete: list[str] = []
        for cid, meta in zip(all_items.get("ids", []), all_items.get("metadatas", [])):
            meta = meta or {}
            if meta.get("document_id") == identifier or meta.get("source") == identifier:
                ids_to_delete.append(cid)

        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
            logger.info("Deleted %d chunks matching '%s'", len(ids_to_delete), identifier)
        return len(ids_to_delete)

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """Return every indexed chunk with id, content, and metadata."""
        res = self.collection.get(include=["documents", "metadatas"])
        out: list[dict[str, Any]] = []
        for cid, text, meta in zip(
            res.get("ids", []),
            res.get("documents", []),
            res.get("metadatas", []),
        ):
            meta = meta or {}
            out.append(
                {
                    "chunk_id": str(meta.get("chunk_id") or cid),
                    "chroma_id": str(cid),
                    "document_id": str(meta.get("document_id") or meta.get("source") or "unknown"),
                    "source": str(meta.get("source") or "unknown"),
                    "page": int(meta.get("page", 0)) if str(meta.get("page", "")).isdigit() else 1,
                    "section_heading": str(meta.get("section_heading") or ""),
                    "content": text or "",
                    "metadata": meta,
                }
            )
        return out

    def list_documents(self) -> list[dict[str, Any]]:
        """Summarize indexed documents with page counts, chunk counts, and timestamps."""
        chunks = self.get_all_chunks()
        grouped: dict[str, dict[str, Any]] = {}
        for c in chunks:
            source = c["source"]
            meta = c["metadata"]
            doc_id = c["document_id"]
            if source not in grouped:
                grouped[source] = {
                    "document_id": doc_id,
                    "source": source,
                    "chunk_count": 0,
                    "pages": set(),
                    "total_pages": int(meta.get("total_pages") or 0),
                    "content_hash": str(meta.get("content_hash") or ""),
                    "ingestion_timestamp": str(meta.get("ingestion_timestamp") or ""),
                }
            entry = grouped[source]
            entry["chunk_count"] += 1
            entry["pages"].add(c["page"])

        result: list[dict[str, Any]] = []
        for entry in sorted(grouped.values(), key=lambda d: d["source"].lower()):
            result.append(
                {
                    "document_id": entry["document_id"],
                    "source": entry["source"],
                    "chunk_count": entry["chunk_count"],
                    "page_count": entry["total_pages"] or len(entry["pages"]),
                    "content_hash": entry["content_hash"],
                    "ingestion_timestamp": entry["ingestion_timestamp"],
                }
            )
        return result

    def count(self) -> int:
        return int(self.collection.count())

    def reset_collection(self) -> None:
        """Delete and recreate the collection (used for clean reindexing)."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )


def create_vector_store(chunks: list[DocumentChunk], persist_directory: Optional[str] = None) -> VectorStoreManager:
    """Backward-compatible helper to create/update the persistent Chroma vector store."""
    manager = VectorStoreManager(persist_directory=persist_directory)
    manager.upsert_chunks(chunks)
    return manager
