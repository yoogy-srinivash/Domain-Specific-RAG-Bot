"""Unit tests for BM25, Reciprocal Rank Fusion, and CrossEncoderReranker."""

from app.retrieval.bm25_retriever import BM25Retriever, tokenize_technical
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import CrossEncoderReranker
from app.schemas import RetrievedChunk


def _chunk(cid: str, text: str, **kwargs) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id=kwargs.get("document_id", "doc_1"),
        content=text,
        source=kwargs.get("source", "guide.md"),
        page=kwargs.get("page", 1),
        dense_score=kwargs.get("dense_score"),
        bm25_score=kwargs.get("bm25_score"),
        dense_rank=kwargs.get("dense_rank"),
        bm25_rank=kwargs.get("bm25_rank"),
    )


def test_technical_tokenizer_preserves_flags_and_identifiers():
    toks = tokenize_technical("Use git commit --amend and __init__ with snake_case_var")
    assert "--amend" in toks
    assert "__init__" in toks
    assert "snake_case_var" in toks
    assert "snake" in toks


def test_bm25_retriever_exact_keyword_match():
    bm25 = BM25Retriever()
    bm25.build_index([
        {"chunk_id": "c1", "document_id": "d1", "source": "a.md", "page": 1, "content": "Python uses indentation for code blocks."},
        {"chunk_id": "c2", "document_id": "d1", "source": "a.md", "page": 2, "content": "Use git commit --amend to modify the latest commit message."},
        {"chunk_id": "c3", "document_id": "d1", "source": "a.md", "page": 3, "content": "Dictionaries map unique keys to values in Python."},
    ])
    res = bm25.retrieve("git commit --amend", top_k=5)
    assert len(res) >= 1
    assert res[0].chunk_id == "c2"
    assert res[0].bm25_score is not None and res[0].bm25_score > 0
    assert res[0].bm25_rank == 1


def test_bm25_handles_empty_index_and_empty_query():
    bm25 = BM25Retriever()
    assert bm25.retrieve("python") == []
    bm25.build_index([{"chunk_id": "c1", "content": "hello world"}])
    assert bm25.retrieve("") == []


def test_rrf_deduplicates_and_preserves_ranks():
    dense = [
        _chunk("c1", "doc one", dense_score=0.9, dense_rank=1),
        _chunk("c2", "doc two", dense_score=0.7, dense_rank=2),
    ]
    sparse = [
        _chunk("c2", "doc two", bm25_score=4.5, bm25_rank=1),
        _chunk("c3", "doc three", bm25_score=3.1, bm25_rank=2),
    ]
    fused = reciprocal_rank_fusion(dense, sparse, rrf_k=60, top_n=5)
    assert [c.chunk_id for c in fused][:2] == ["c2", "c1"]
    top = fused[0]
    assert top.dense_rank == 2
    assert top.bm25_rank == 1
    assert top.dense_score == 0.7
    assert top.bm25_score == 4.5
    assert abs(top.rrf_score - (1 / 62 + 1 / 61)) < 1e-9


class _FakeCrossEncoder:
    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        return [1.2 if "relevant" in doc else -4.5 for _, doc in pairs]


def test_reranker_preserves_raw_scores_and_deduplicates():
    reranker = CrossEncoderReranker(model=_FakeCrossEncoder())
    candidates = [
        _chunk("c1", "unrelated passage"),
        _chunk("c2", "highly relevant answer passage"),
        _chunk("c2_dup", "highly relevant answer passage"),
    ]
    out = reranker.rerank("question", candidates, top_n=5, deduplicate=True)
    assert len(out) == 2
    assert out[0].chunk_id == "c2"
    assert out[0].reranker_score == 1.2
    assert out[1].reranker_score == -4.5


def test_reranker_handles_empty_candidates():
    reranker = CrossEncoderReranker(model=_FakeCrossEncoder())
    assert reranker.rerank("query", [], top_n=5) == []
