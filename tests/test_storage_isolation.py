"""Tests verifying strict storage isolation between user documents and benchmark data."""

from pathlib import Path

from app.ingestion.embedder import VectorStoreManager
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.bm25_retriever import BM25Retriever


class _FakeEmbedder:
    """Fast deterministic embedding model stub for unit tests."""

    def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):
        vectors = []
        for t in texts:
            length = max(len(t), 1)
            vectors.append([
                float(t.lower().count("python") + 1) / length,
                float(t.lower().count("git") + 1) / length,
                float(t.lower().count("user") + 1) / length,
                float(t.lower().count("benchmark") + 1) / length,
            ])
        return vectors


def _make_pipeline(tmp_path: Path, scope: str) -> IngestionPipeline:
    data_dir = tmp_path / ("uploads" if scope == "user" else "benchmark_corpus")
    chroma_dir = tmp_path / f"{scope}_chroma"
    bm25_path = tmp_path / f"{scope}_bm25" / "bm25_index.json"
    data_dir.mkdir(parents=True, exist_ok=True)
    vs = VectorStoreManager(
        persist_directory=chroma_dir,
        collection_name=f"{scope}_docs",
        embedding_model=_FakeEmbedder(),
    )
    bm25 = BM25Retriever(index_path=bm25_path)
    return IngestionPipeline(
        vector_store=vs,
        bm25_retriever=bm25,
        data_dir=data_dir,
        scope=scope,  # type: ignore[arg-type]
    )


def test_fresh_user_install_starts_with_zero_documents(tmp_path: Path):
    user_pipe = _make_pipeline(tmp_path, "user")
    assert user_pipe.vector_store.count() == 0
    assert user_pipe.vector_store.list_documents() == []
    assert len(user_pipe.bm25_retriever) == 0


def test_benchmark_ingestion_never_contaminates_user_storage(tmp_path: Path):
    user_pipe = _make_pipeline(tmp_path, "user")
    bench_pipe = _make_pipeline(tmp_path, "benchmark")

    # Populate benchmark corpus only
    (bench_pipe.data_dir / "Week1_PythonBasics.md").write_text(
        "# Python Basics\nPython uses indentation for blocks.", encoding="utf-8"
    )
    (bench_pipe.data_dir / "Week3_VersionControl.md").write_text(
        "# Git\nGit is a distributed version control system.", encoding="utf-8"
    )
    bench_pipe.ingest_directory(reindex=True)
    assert bench_pipe.vector_store.count() > 0
    assert len(bench_pipe.bm25_retriever) == bench_pipe.vector_store.count()

    # User storage must remain completely empty
    assert user_pipe.vector_store.count() == 0
    assert user_pipe.vector_store.list_documents() == []
    assert len(user_pipe.bm25_retriever) == 0

    # User reindex must only scan user uploads directory
    res = user_pipe.ingest_directory(reindex=True)
    assert res["files_processed"] == 0
    assert user_pipe.vector_store.count() == 0


def test_delete_removes_managed_file_chroma_bm25_and_persists_across_restart(tmp_path: Path):
    user_pipe = _make_pipeline(tmp_path, "user")
    bench_pipe = _make_pipeline(tmp_path, "benchmark")

    # Create a genuine user document + an external source file outside managed storage
    external_dir = tmp_path / "external_originals"
    external_dir.mkdir()
    external_file = external_dir / "keep_me.txt"
    external_file.write_text("Original user file outside managed storage.", encoding="utf-8")

    managed_file = user_pipe.data_dir / "user_notes.md"
    managed_file.write_text("# User Notes\nThis is private user content about project planning.", encoding="utf-8")
    user_pipe.ingest_file(managed_file)

    assert user_pipe.vector_store.count() == 1
    assert len(user_pipe.bm25_retriever) == 1
    assert managed_file.exists()

    # Delete managed document
    del_res = user_pipe.delete_document("user_notes.md")
    assert del_res["deleted_chunks"] == 1
    assert del_res["deleted_files"] == ["user_notes.md"]
    assert not managed_file.exists()
    assert user_pipe.vector_store.count() == 0
    assert len(user_pipe.bm25_retriever) == 0

    # Attempting to delete an external file name must NEVER delete files outside data/uploads
    user_pipe.delete_document("keep_me.txt")
    assert external_file.exists()

    # Simulate benchmark execution + user reindex + restart
    (bench_pipe.data_dir / "Week2_Python.md").write_text("# Week 2\nBenchmark content.", encoding="utf-8")
    bench_pipe.ingest_directory(reindex=True)

    restarted_user = _make_pipeline(tmp_path, "user")
    restarted_user.ingest_directory(reindex=True)
    assert restarted_user.vector_store.count() == 0
    assert restarted_user.vector_store.list_documents() == []
    assert len(restarted_user.bm25_retriever) == 0
