"""Idempotent ingestion pipeline with isolated user/benchmark storage and BM25 sync."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

from app.config import StorageScope, get_settings
from app.ingestion.chunker import chunk_documents
from app.ingestion.embedder import VectorStoreManager
from app.ingestion.loader import load_documents, load_file
from app.logging_config import get_logger
from app.retrieval.bm25_retriever import BM25Retriever

logger = get_logger("ingestion.pipeline")


class IngestionPipeline:
    """Coordinates extraction, chunking, ChromaDB upsert, BM25 sync, and safe deletion.

    Always scoped explicitly to either:
    - `user` (default): `data/uploads/`, `storage/user_chroma/`, `storage/user_bm25/`
    - `benchmark`: `data/benchmark/corpus/`, `storage/benchmark_chroma/`, `storage/benchmark_bm25/`
    """

    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        data_dir: Optional[str | Path] = None,
        scope: StorageScope = "user",
    ):
        self.settings = get_settings()
        self.scope: StorageScope = scope
        paths = self.settings.resolve_storage_paths(scope)

        self.data_dir = Path(data_dir or paths["data_dir"])
        self.vector_store = (
            vector_store
            if vector_store is not None
            else VectorStoreManager(
                persist_directory=paths["chroma_dir"],
                collection_name=str(paths["collection_name"]),
            )
        )
        self.bm25_retriever = (
            bm25_retriever
            if bm25_retriever is not None
            else BM25Retriever(index_path=paths["bm25_path"])
        )

    @classmethod
    def for_benchmark(cls, embedding_model: Any = None) -> "IngestionPipeline":
        """Create an IngestionPipeline strictly isolated to benchmark storage."""
        settings = get_settings()
        paths = settings.resolve_storage_paths("benchmark")
        return cls(
            vector_store=VectorStoreManager.for_benchmark(embedding_model=embedding_model),
            bm25_retriever=BM25Retriever(index_path=paths["bm25_path"]),
            data_dir=paths["data_dir"],
            scope="benchmark",
        )

    def sync_bm25(self) -> int:
        """Rebuild and persist BM25 index strictly from this pipeline's ChromaDB chunks."""
        all_chunks = self.vector_store.get_all_chunks()
        self.bm25_retriever.build_index(all_chunks)
        if self.bm25_retriever.index_path:
            self.bm25_retriever.save()
        logger.info(
            "Synchronized %s BM25 index with %d ChromaDB chunks",
            self.scope,
            len(all_chunks),
        )
        return len(all_chunks)

    def check_consistency(self) -> dict[str, Any]:
        """Verify ChromaDB and BM25 indexes contain the same chunk IDs."""
        chroma_chunks = self.vector_store.get_all_chunks()
        chroma_ids = {c["chunk_id"] for c in chroma_chunks}
        bm25_ids = set(self.bm25_retriever.chunk_ids)
        missing_in_bm25 = sorted(chroma_ids - bm25_ids)
        extra_in_bm25 = sorted(bm25_ids - chroma_ids)
        return {
            "scope": self.scope,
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

    def ingest_directory(
        self,
        data_dir: Optional[str | Path] = None,
        reindex: bool = False,
    ) -> dict[str, Any]:
        """Ingest all supported documents strictly inside the target storage directory."""
        target = Path(data_dir) if data_dir is not None else self.data_dir
        target.mkdir(parents=True, exist_ok=True)

        if reindex:
            logger.info("Resetting %s vector store for clean reindex of %s...", self.scope, target)
            self.vector_store.reset_collection()

        pages = load_documents(target)
        if not pages:
            bm25_count = self.sync_bm25()
            return {
                "status": "empty",
                "scope": self.scope,
                "files_processed": 0,
                "chunks_indexed": 0,
                "bm25_synced_chunks": bm25_count,
            }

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
            "scope": self.scope,
            "files_processed": len(by_source),
            "chunks_indexed": total_chunks,
            "bm25_synced_chunks": bm25_count,
            "details": results,
        }

    def _delete_managed_file(self, filename: str) -> bool:
        """Delete a file ONLY if it resolves strictly inside `self.data_dir`."""
        try:
            managed_root = self.data_dir.resolve()
            candidate = (self.data_dir / Path(filename).name).resolve()
            if managed_root not in candidate.parents:
                logger.warning("Refusing to delete path outside managed storage: %s", candidate)
                return False
            if candidate.exists() and candidate.is_file():
                candidate.unlink()
                logger.info("Deleted managed file: %s", candidate)
                return True
        except Exception as exc:
            logger.warning("Could not delete managed file '%s': %s", filename, exc)
        return False

    def delete_document(self, identifier: str, delete_file: bool = True) -> dict[str, Any]:
        """Delete a document from ChromaDB, BM25, and (optionally) application-managed disk storage."""
        sources_to_remove = set(self.vector_store.get_document_sources(identifier))
        # Also handle direct filename match if the file exists in managed storage
        if Path(identifier).name == identifier:
            sources_to_remove.add(identifier)

        deleted_chunks = self.vector_store.delete_document(identifier)
        bm25_count = self.sync_bm25()

        deleted_files: list[str] = []
        if delete_file:
            for src in sorted(sources_to_remove):
                if self._delete_managed_file(src):
                    deleted_files.append(src)

        return {
            "scope": self.scope,
            "deleted_chunks": deleted_chunks,
            "deleted_files": deleted_files,
            "bm25_synced_chunks": bm25_count,
        }


def run_ingestion(
    reindex: bool = False,
    data_dir: Optional[str] = None,
    scope: StorageScope = "user",
) -> dict[str, Any]:
    """Convenience entrypoint for CLI and scripts."""
    return IngestionPipeline(scope=scope).ingest_directory(data_dir=data_dir, reindex=reindex)


def main() -> None:
    parser = argparse.ArgumentParser(description="Domain-Specific RAG Document Ingestion CLI")
    parser.add_argument("--scope", choices=["user", "benchmark"], default="user", help="Target isolated storage")
    parser.add_argument("--dir", type=str, default=None, help="Directory containing PDF/TXT/MD files")
    parser.add_argument("--file", type=str, default=None, help="Single file to ingest")
    parser.add_argument("--reindex", action="store_true", help="Reset collection and reindex all files")
    parser.add_argument("--force", action="store_true", help="Force re-indexing of a single file")
    parser.add_argument("--delete", type=str, default=None, help="Delete by document_id or filename")
    parser.add_argument("--keep-file", action="store_true", help="Keep disk file when deleting from indexes")
    parser.add_argument("--sync-bm25", action="store_true", help="Rebuild BM25 index from ChromaDB")
    parser.add_argument("--check", action="store_true", help="Check ChromaDB/BM25 consistency")
    args = parser.parse_args()

    pipeline = IngestionPipeline(scope=args.scope)
    if args.delete:
        print(pipeline.delete_document(args.delete, delete_file=not args.keep_file))
    elif args.check:
        print(pipeline.check_consistency())
    elif args.sync_bm25:
        print({"scope": args.scope, "bm25_synced_chunks": pipeline.sync_bm25()})
    elif args.file:
        print(pipeline.ingest_file(args.file, force=args.force))
    else:
        print(pipeline.ingest_directory(data_dir=args.dir, reindex=args.reindex))


if __name__ == "__main__":
    main()
