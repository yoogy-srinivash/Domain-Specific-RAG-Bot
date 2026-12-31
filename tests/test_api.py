"""FastAPI endpoint tests with mocked RAGService dependencies."""

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.schemas import (
    EvidenceAssessment,
    GenerationResult,
    LatencyBreakdown,
    VerificationReport,
)


class _FakeVectorStore:
    def list_documents(self):
        return [
            {
                "document_id": "doc_week3",
                "source": "Week3_VersionControl.pdf",
                "chunk_count": 42,
                "page_count": 12,
                "content_hash": "abc123",
                "ingestion_timestamp": "2026-01-01T00:00:00+00:00",
            }
        ]


class _FakeLogger:
    def get_history(self, limit=50):
        return [{"query_id": "q1", "question": "What is Git?", "abstained": False}]


class _FakeService:
    vector_store = _FakeVectorStore()
    query_logger = _FakeLogger()

    def health_status(self):
        return {"status": "ok", "ollama_available": False, "installed_models": []}

    def answer_query(self, req):
        return GenerationResult(
            query_id="q-test-1",
            question=req.question,
            rewritten_query=None,
            answer="Git is a distributed version control system [1].",
            references=[{"index": 1, "source": "Week3_VersionControl.pdf", "page": 1, "excerpt": "Git is..."}],
            evidence=EvidenceAssessment(True, 0.78, False, "High", "none"),
            verification=VerificationReport("verified", 1.0, 1.0, 0, 1, [1]),
            refusal_reason="none",
            abstained=False,
            retrieval_mode=req.retrieval_mode or "hybrid_rerank",
            model_name="phi3:mini",
            retrieved_chunks=[],
            latency=LatencyBreakdown(retrieval_ms=12.0, total_ms=45.0),
        )

    def get_metrics(self):
        return {"available": False, "ablation": None, "errors": []}


def test_api_health_documents_query_history_metrics():
    app = create_app(service_override=_FakeService())  # type: ignore[arg-type]
    client = TestClient(app)

    h = client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert "X-Request-ID" in h.headers

    docs = client.get("/api/v1/documents")
    assert docs.status_code == 200
    assert docs.json()[0]["source"] == "Week3_VersionControl.pdf"

    q = client.post("/api/v1/query", json={"question": "What is Git?"})
    assert q.status_code == 200
    data = q.json()
    assert data["abstained"] is False
    assert data["verification"]["status"] == "verified"

    hist = client.get("/api/v1/history")
    assert hist.status_code == 200
    assert hist.json()["count"] == 1

    m = client.get("/api/v1/metrics")
    assert m.status_code == 200


def test_api_rejects_disallowed_upload_extension():
    app = create_app(service_override=_FakeService())  # type: ignore[arg-type]
    client = TestClient(app)
    resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("malware.exe", b"binary", "application/octet-stream")},
    )
    assert resp.status_code == 400
