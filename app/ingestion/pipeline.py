"""Idempotent ingestion pipeline with CLI support, duplicate detection, and BM25 sync."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

from app.config import get_settings
from app.ingestion.chunker import chunk_documents
from app.ingestion.embedder import VectorStoreManager
from app.ingestion.loader import load_documents, load_file
from app.logging_config import get_logger
from app.retrieval.bm25_retriever import BM25Retriever

logger = get_logger("ingestion.pipeline")


class IngestionPipeline:
    """Coordinates document extraction, chunking, ChromaDB upsert, and BM25 sync."""

    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
    ):
        self.settings = get_settings()
        self.vector_store = vector_store or VectorStoreManager()
        self.bm25_retriever = bm25_retriever or BM25Retriever(
            index_path=self.settings.bm25_index_path
        )

    def sync_bm25(self) -> int:
        """Rebuild and persist BM25 index strictly from current ChromaDB chunks."""
        all_chunks = self.vector_store.get_all_chunks()
        self.bm25_retriever.build_index(all_chunks)
        self.bm25_retriever.save()
        logger.info("Synchronized BM25 index with %d ChromaDB chunks", len(all_chunks))
        return len(all_chunks)

    def check_consistency(self) -> dict[str, Any]:
        """Verify ChromaDB and BM25 indexes contain the same chunk IDs."""
        chroma_chunks = self.vector_store.get_all_chunks()
        chroma_ids = {c["chunk_id"] for c in chroma_chunks}
        bm25_ids = set(self.bm25_retriever.chunk_ids)
        missing_in_bm25 = sorted(chroma_ids - bm25_ids)
        extra_in_bm25 = sorted(bm25_ids - chroma_ids)
        return {
            "consistent": len(missing_in_bm25) == 0 and len(extra_in_bm25) == 0,
            "chroma_count": len(chroma_ids),
            "bm25_count": len(bm25_ids),
            "missing_in_bm25": len(missing_in_bm25),
            "extra_in_bm25": len(extra_in_bm25),
        }

    def ingest_file(self, file_path: str | Path, force: bool = False) -> dict[str, Any]:
        """Ingest a single file idempotently, skipping duplicates unless force=True."""
        path = Path(file_path)
        pages = load_file(path)
        if not pages:
            return {
                "status": "skipped",
                "reason": "empty_document",
                "source": path.name,
                "chunks_indexed": 0,
            }

        file_hash = pages[0].content_hash
        doc_id = pages[0].document_id
        if not force and self.vector_store.has_content_hash(file_hash):
            logger.info("Skipping duplicate document: %s (hash=%s)", path.name, file_hash[:12])
            return {
                "status": "skipped",
                "reason": "duplicate",
                "document_id": doc_id,
                "source": path.name,
                "chunks_indexed": 0,
            }

        # Remove older version of same filename before re-indexing
        if force:
            self.vector_store.delete_document(path.name)

        chunks = chunk_documents(pages)
        count = self.vector_store.upsert_chunks(chunks)
        self.sync_bm25()

        return {
            "status": "indexed",
            "document_id": doc_id,
            "source": path.name,
            "page_count": pages[0].total_pages,
            "chunks_indexed": count,
            "content_hash": file_hash,
        }

    def ingest_directory(self, data_dir: Optional[str | Path] = None, reindex: bool = False) -> dict[str, Any]:
        """Ingest all supported documents in a directory."""
        target = Path(data_dir or self.settings.data_dir)
        if reindex:
            logger.info("Resetting vector store for clean reindex...")
            self.vector_store.reset_collection()

        pages = load_documents(target)
        if not pages:
            return {"status": "empty", "files_processed": 0, "chunks_indexed": 0}

        by_source: dict[str, list] = {}
        for p in pages:
            by_source.setdefault(p.source, []).append(p)

        results = []
        total_chunks = 0
        for source, doc_pages in sorted(by_source.items()):
            file_hash = doc_pages[0].content_hash
            if not reindex and self.vector_store.has_content_hash(file_hash):
                results.append({"source": source, "status": "skipped", "reason": "duplicate", "chunks": 0})
                continue
            self.vector_store.delete_document(source)
            chunks = chunk_documents(doc_pages)
            count = self.vector_store.upsert_chunks(chunks)
            total_chunks += count
            results.append({"source": source, "status": "indexed", "chunks": count})

        bm25_count = self.sync_bm25()
        return {
            "status": "complete",
            "files_processed": len(by_source),
            "chunks_indexed": total_chunks,
            "bm25_synced_chunks": bm25_count,
            "details": results,
        }

    def delete_document(self, identifier: str) -> dict[str, Any]:
        """Delete a document from ChromaDB and re-sync BM25."""
        deleted = self.vector_store.delete_document(identifier)
        bm25_count = self.sync_bm25()
        return {
            "deleted_chunks": deleted,
            "bm25_synced_chunks": bm25_count,
        }


def run_ingestion(reindex: bool = False, data_dir: Optional[str] = None) -> dict[str, Any]:
    """Convenience entrypoint for CLI and scripts."""
    return IngestionPipeline().ingest_directory(data_dir=data_dir, reindex=reindex)


def main() -> None:
    parser = argparse.ArgumentParser(description="Domain-Specific RAG Document Ingestion CLI")
    parser.add_argument("--dir", type=str, default=None, help="Directory containing PDF/TXT/MD files")
    parser.add_argument("--file", type=str, default=None, help="Single file to ingest")
    parser.add_argument("--reindex", action="store_true", help="Reset collection and reindex all files")
    parser.add_argument("--force", action="store_true", help="Force re-indexing of a single file")
    parser.add_argument("--delete", type=str, default=None, help="Delete by document_id or filename")
    parser.add_argument("--sync-bm25", action="store_true", help="Rebuild BM25 index from ChromaDB")
    parser.add_argument("--check", action="store_true", help="Check ChromaDB/BM25 consistency")
    args = parser.parse_args()

    pipeline = IngestionPipeline()
    if args.delete:
        print(pipeline.delete_document(args.delete))
    elif args.check:
        print(pipeline.check_consistency())
    elif args.sync_bm25:
        print({"bm25_synced_chunks": pipeline.sync_bm25()})
    elif args.file:
        print(pipeline.ingest_file(args.file, force=args.force))
    else:
        print(pipeline.ingest_directory(data_dir=args.dir, reindex=args.reindex))


if __name__ == "__main__":
    main()
