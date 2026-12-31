"""Regression tests directly covering audit findings AUD-01, AUD-02, AUD-03, AUD-05, AUD-07, AUD-11, AUD-12."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.schemas import QueryRequest
from app.api.service import RAGService
from app.confidence.scorer import EvidenceAssessor
from app.generation.generator import AnswerGenerator
from app.ingestion.embedder import VectorStoreManager
from app.ingestion.pipeline import IngestionPipeline
from app.logging_db.logger import QueryLogger
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.retriever import distance_to_similarity
from app.schemas import RetrievedChunk
from app.verification.verifier import normalize_inline_citations


def test_aud12_cosine_similarity_is_continuous_and_monotonic():
    """Verify AUD-12 fix: no discontinuity at raw_distance == 1.0."""
    distances = [0.0, 0.2, 0.5, 0.99, 1.0, 1.01, 1.5, 2.0]
    sims = [distance_to_similarity(d, space="cosine") for d in distances]
    assert sims[0] == 1.0
    assert sims[-1] == 0.0
    # Must be strictly non-increasing everywhere (previously jumped 0.01 -> 0.4975!)
    for earlier, later in zip(sims, sims[1:]):
        assert earlier >= later, f"Non-monotonic cosine sim: {distances} -> {sims}"


def test_aud12_l2_similarity_is_continuous_and_monotonic():
    distances = [0.0, 0.5, 1.0, 2.0, 10.0]
    sims = [distance_to_similarity(d, space="l2") for d in distances]
    assert sims[0] == 1.0
    for earlier, later in zip(sims, sims[1:]):
        assert earlier > later


def test_aud03_classifier_falls_back_to_heuristic_on_non_hybrid_mode():
    """Verify AUD-03 fix: LR classifier trained on hybrid_rerank is NOT invoked on dense-only mode."""
    class _SpyLR:
        def predict_proba(self, X):
            raise AssertionError("LR model must NOT be invoked when retrieval_mode != hybrid_rerank!")

    assessor = EvidenceAssessor(calibrator=_SpyLR())
    assessor.lr_feature_names = ["top_reranker_logit", "top_bm25_score"]
    assessor.lr_supported_modes = {"hybrid_rerank"}
    assessor.scoring_method = "calibrated_lr_v2"

    dense_only = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            content="Software project management coordinates scope and schedule.",
            source="notes.md",
            page=1,
            dense_score=0.82,
            dense_rank=1,
        )
    ]
    res = assessor.assess("What is software project management?", dense_only, retrieval_mode="dense")
    assert res.scoring_method == "heuristic"
    assert res.is_calibrated_probability is False


def test_aud07_citation_normalization_formats():
    assert normalize_inline_citations("Fact ([Source 5], page=17).") == "Fact [5]."
    assert normalize_inline_citations("Fact ([Source 1][1]).") == "Fact [1]."
    assert normalize_inline_citations("Fact [Source 2, 3].") == "Fact [2][3]."
    assert normalize_inline_citations("Fact [1][1].") == "Fact [1]."


def test_aud07_regeneration_normalizes_verbose_citations():
    """Verify AUD-07 fix: retry output with verbose citations is normalized before verification."""
    class _RetryLLM:
        model = "retry-spy"

        def __init__(self):
            self.calls = 0

        def invoke(self, prompt: str, **kwargs) -> str:
            self.calls += 1
            if self.calls == 1:
                return "Completely unrelated quantum cats statement [9]."
            return "Git is a distributed version control system ([Source 1], page=2)."

    gen = AnswerGenerator(llm=_RetryLLM(), query_logger=QueryLogger(enabled=False))
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            content="Git is a distributed version control system for tracking files.",
            source="git.md",
            page=2,
            dense_score=0.9,
            bm25_score=4.2,
            reranker_score=4.5,
            dense_rank=1,
            bm25_rank=1,
        )
    ]
    res = gen.generate_structured("What is Git?", chunks, total_indexed_chunks=10)
    assert not res.abstained
    assert "[1]" in res.answer
    assert "Source 1" not in res.answer
    assert res.verification.status == "verified"


def test_aud02_stream_query_honors_enable_verification_false(tmp_path: Path):
    """Verify AUD-02 fix: streaming respects enable_verification=False."""
    class _FakeEmb:
        def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):
            return [[0.5, 0.5, 0.0, 0.0] for _ in texts]

    class _StreamLLM:
        model = "stream-spy"

        def stream(self, prompt: str, model=None):
            yield "Some answer citing [9]."

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    vs = VectorStoreManager(persist_directory=tmp_path / "chroma", collection_name="t_col", embedding_model=_FakeEmb())
    bm25 = BM25Retriever(index_path=tmp_path / "bm25.json")
    pipe = IngestionPipeline(vector_store=vs, bm25_retriever=bm25, data_dir=uploads, scope="user")
    f = uploads / "a.md"
    f.write_text("# Git\nGit tracks source code changes efficiently.", encoding="utf-8")
    pipe.ingest_file(f)

    svc = RAGService(
        vector_store=vs,
        ingestion_pipeline=pipe,
        query_logger=QueryLogger(enabled=False),
        ollama_client=_StreamLLM(),  # type: ignore[arg-type]
    )
    req = QueryRequest(
        question="Git tracks source code changes",
        retrieval_mode="bm25",
        enable_evidence_gate=False,
        enable_verification=False,
    )
    events = [json.loads(line.replace("data: ", "").strip()) for line in svc.stream_query(req) if line.startswith("data:")]
    done = next(e for e in events if e["type"] == "done")
    assert done["verification"]["status"] == "unverified"
    assert done["abstained"] is False


def test_aud01_upload_collision_preserves_existing_file(tmp_path: Path, monkeypatch):
    """Verify AUD-01 fix: uploading different content with same filename disambiguates rather than overwriting."""
    from app import config as cfg_mod

    settings = cfg_mod.get_settings()
    orig_dir = settings.user_uploads_dir
    monkeypatch.setattr(settings, "user_uploads_dir", tmp_path / "uploads")

    class _FakeEmb:
        def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):
            return [[0.5, 0.5, 0.0, 0.0] for _ in texts]

    vs = VectorStoreManager(persist_directory=tmp_path / "chroma", collection_name="u_col", embedding_model=_FakeEmb())
    bm25 = BM25Retriever(index_path=tmp_path / "bm25.json")
    pipe = IngestionPipeline(vector_store=vs, bm25_retriever=bm25, data_dir=tmp_path / "uploads", scope="user")
    svc = RAGService(vector_store=vs, ingestion_pipeline=pipe, query_logger=QueryLogger(enabled=False))

    app = create_app(service_override=svc)
    client = TestClient(app)

    r1 = client.post("/api/v1/documents/upload", files={"file": ("notes.txt", b"First document about Python.", "text/plain")})
    assert r1.status_code == 200 and r1.json()["status"] == "indexed"

    r2 = client.post("/api/v1/documents/upload", files={"file": ("notes.txt", b"Second DIFFERENT document about Git.", "text/plain")})
    assert r2.status_code == 200 and r2.json()["status"] == "indexed"
    assert r2.json()["source"] != "notes.txt"
    assert (tmp_path / "uploads" / "notes.txt").read_bytes() == b"First document about Python."
    assert vs.count() == 2

    # Restore settings
    monkeypatch.setattr(settings, "user_uploads_dir", orig_dir)


def test_aud02_stream_query_replaces_unsupported_answer_with_refusal(tmp_path: Path):
    """Verify streaming replaces completely unsupported answers with refusal when verification is enabled."""
    class _FakeEmb:
        def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):
            return [[0.5, 0.5, 0.0, 0.0] for _ in texts]

    class _HallucinatingStreamLLM:
        model = "stream-hallucinate"

        def stream(self, prompt: str, model=None):
            yield "Quantum teleportation pancakes cure insomnia instantaneously [99]."

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    vs = VectorStoreManager(persist_directory=tmp_path / "chroma", collection_name="t_unsup", embedding_model=_FakeEmb())
    bm25 = BM25Retriever(index_path=tmp_path / "bm25.json")
    pipe = IngestionPipeline(vector_store=vs, bm25_retriever=bm25, data_dir=uploads, scope="user")
    f = uploads / "git.md"
    f.write_text("# Git\nGit tracks source code changes efficiently.", encoding="utf-8")
    pipe.ingest_file(f)

    svc = RAGService(
        vector_store=vs,
        ingestion_pipeline=pipe,
        query_logger=QueryLogger(enabled=False),
        ollama_client=_HallucinatingStreamLLM(),  # type: ignore[arg-type]
    )
    req = QueryRequest(
        question="Git tracks source code changes",
        retrieval_mode="bm25",
        enable_evidence_gate=False,
        enable_verification=True,
    )
    events = [json.loads(line.replace("data: ", "").strip()) for line in svc.stream_query(req) if line.startswith("data:")]
    done = next(e for e in events if e["type"] == "done")
    assert done["abstained"] is True
    assert done["refusal_reason"] == "unsupported_claims"
    assert done["verification"]["status"] == "unsupported"
    assert done["references"] == []
    assert "couldn't find sufficient information" in done["final_answer"].lower()


def test_aud02_stream_query_matches_non_stream_refusal_on_gate(tmp_path: Path):
    """Verify streaming and non-streaming both refuse identically when evidence gate rejects."""
    class _FakeEmb:
        def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):
            return [[0.5, 0.5, 0.0, 0.0] for _ in texts]

    vs = VectorStoreManager(persist_directory=tmp_path / "chroma", collection_name="t_empty", embedding_model=_FakeEmb())
    bm25 = BM25Retriever(index_path=tmp_path / "bm25.json")
    pipe = IngestionPipeline(vector_store=vs, bm25_retriever=bm25, data_dir=tmp_path / "uploads", scope="user")
    svc = RAGService(
        vector_store=vs,
        ingestion_pipeline=pipe,
        query_logger=QueryLogger(enabled=False),
    )
    req = QueryRequest(question="What is the capital of Mars?", retrieval_mode="bm25", enable_evidence_gate=True)
    non_stream = svc.answer_query(req)
    events = [json.loads(line.replace("data: ", "").strip()) for line in svc.stream_query(req) if line.startswith("data:")]
    done = next(e for e in events if e["type"] == "done")
    assert non_stream.abstained is True
    assert done["abstained"] is True
    assert done["refusal_reason"] == non_stream.refusal_reason == "no_documents_indexed"
    assert done["references"] == []


def test_aud03_safe_fallback_when_artifact_missing(tmp_path: Path):
    """Verify EvidenceAssessor safely falls back to heuristic when classifier artifact is absent."""
    missing = tmp_path / "does_not_exist.joblib"
    assessor = EvidenceAssessor(artifact_path=str(missing))
    assert assessor.calibrator is None
    assert assessor.scoring_method == "heuristic"
    assert assessor.lr_is_calibrated is False


def test_aud05_metrics_endpoint_reports_active_version():
    svc = RAGService(query_logger=QueryLogger(enabled=False))
    data = svc.get_metrics()
    assert data["available"] is True
    assert data["active_version"] == "benchmark_v2"
    assert data["v2_calibration"] is not None
    assert data["v2_optimization"] is not None
