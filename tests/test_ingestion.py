"""Unit tests for document chunking, token-limit guards, and metadata preservation."""

from app.ingestion.chunker import chunk_documents, estimate_tokens
from app.ingestion.loader import ExtractedPage, compute_sha256, make_document_id


def _sample_page(text: str, page: int = 1, heading: str = "Intro") -> ExtractedPage:
    h = compute_sha256(text)
    return ExtractedPage(
        document_id=make_document_id("sample.md", h),
        source="sample.md",
        page=page,
        content=text,
        content_hash=h,
        section_heading=heading,
        total_pages=1,
        ingestion_timestamp="2026-01-01T00:00:00+00:00",
        extra_metadata={"file_type": "md"},
    )


def test_chunking_preserves_metadata_and_stable_ids():
    text = ("Python lists are mutable sequences used to store ordered items. " * 15).strip()
    page = _sample_page(text, page=3, heading="Python Lists")

    chunks_run1 = chunk_documents([page], chunk_size=300, chunk_overlap=50, max_tokens=200)
    chunks_run2 = chunk_documents([page], chunk_size=300, chunk_overlap=50, max_tokens=200)

    assert len(chunks_run1) >= 2
    assert [c.chunk_id for c in chunks_run1] == [c.chunk_id for c in chunks_run2]
    assert chunks_run1[0].source == "sample.md"
    assert chunks_run1[0].page == 3
    assert chunks_run1[0].section_heading == "Python Lists"
    assert chunks_run1[0].content_hash == page.content_hash
    assert chunks_run1[0].document_id == page.document_id


def test_chunking_enforces_token_limit():
    long_text = " ".join(f"identifier_{i}" for i in range(600))
    page = _sample_page(long_text)
    chunks = chunk_documents([page], chunk_size=2000, chunk_overlap=100, max_tokens=150)

    assert len(chunks) > 1
    for ch in chunks:
        assert estimate_tokens(ch.content) <= 180


def test_chunking_deduplicates_identical_pages():
    page = _sample_page("Git commits create snapshots of your repository state.")
    chunks = chunk_documents([page, page], chunk_size=400, chunk_overlap=50)
    assert len(chunks) == 1


def test_empty_page_produces_no_chunks():
    page = _sample_page("   \n\t  ")
    assert chunk_documents([page]) == []
