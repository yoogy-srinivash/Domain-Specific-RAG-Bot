"""Unit tests for evidence gating, refusal behavior, and claim-level citation verification."""

from app.confidence.scorer import EvidenceAssessor
from app.generation.generator import AnswerGenerator
from app.logging_db.logger import QueryLogger
from app.schemas import RetrievedChunk
from app.verification.verifier import CitationVerifier, extract_claims, parse_citation_indices


def _chunk(cid: str, text: str, dense=0.8, rerank=2.5, dense_rank=1, bm25_rank=1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id="doc_1",
        content=text,
        source="Week3_VersionControl.pdf",
        page=4,
        dense_score=dense,
        bm25_score=3.5 if bm25_rank else None,
        reranker_score=rerank,
        dense_rank=dense_rank,
        bm25_rank=bm25_rank,
    )


class _SpyLLM:
    def __init__(self, response: str):
        self.model = "spy-model"
        self.response = response
        self.calls = 0

    def invoke(self, prompt: str, **kwargs) -> str:
        self.calls += 1
        return self.response


def test_evidence_gate_distinguishes_no_docs_and_low_evidence():
    assessor = EvidenceAssessor()
    empty_idx = assessor.assess("What is Git?", [], total_indexed_chunks=0)
    assert not empty_idx.sufficient
    assert empty_idx.refusal_reason == "no_documents_indexed"
    assert empty_idx.is_calibrated_probability is False

    no_hits = assessor.assess("What is Git?", [], total_indexed_chunks=100)
    assert not no_hits.sufficient
    assert no_hits.refusal_reason == "no_relevant_evidence"

    weak = [_chunk("c1", "Unrelated cooking recipe about pasta.", dense=0.12, rerank=-6.0, bm25_rank=None)]
    insufficient = assessor.assess("Who won the FIFA World Cup 2022?", weak, total_indexed_chunks=100)
    assert not insufficient.sufficient
    assert insufficient.refusal_reason == "insufficient_evidence"


def test_generator_skips_llm_when_evidence_insufficient():
    llm = _SpyLLM("Should never be called!")
    gen = AnswerGenerator(llm=llm, query_logger=QueryLogger(enabled=False))
    weak = [_chunk("c1", "Random unrelated snippet.", dense=0.10, rerank=-5.5, bm25_rank=None)]
    res = gen.generate_structured("What is quantum entanglement?", weak, total_indexed_chunks=100)
    assert res.abstained is True
    assert res.refusal_reason == "insufficient_evidence"
    assert llm.calls == 0


def test_citation_parsing_and_claim_extraction():
    text = "Git is a distributed version control system [1]. It tracks source code changes locally [1, 2]."
    claims = extract_claims(text)
    assert len(claims) == 2
    assert parse_citation_indices(text) == [1, 2]

    # Verify verbose LLM citation formats are parsed and normalized cleanly
    from app.verification.verifier import normalize_inline_citations

    verbose = "Software project management optimizes resources ([Source 5], page=17). It tracks milestones ([Source 1][1])."
    assert parse_citation_indices(verbose) == [1, 5]
    cleaned = normalize_inline_citations(verbose)
    assert cleaned == "Software project management optimizes resources [5]. It tracks milestones [1]."


def test_verifier_detects_invalid_and_unsupported_citations():
    verifier = CitationVerifier(enable_nli=False)
    chunks = [_chunk("c1", "Git is a distributed version control system that tracks changes in files.")]

    good = verifier.verify("Git is a distributed version control system that tracks changes [1].", chunks)
    assert good.status == "verified"
    assert good.citation_validity_rate == 1.0
    assert good.used_citation_indices == [1]

    bad_idx = verifier.verify("Quantum entanglement links distant particles instantaneously [9].", chunks)
    assert bad_idx.status == "unsupported"
    assert bad_idx.citation_validity_rate == 0.0
    assert bad_idx.unsupported_claim_count == 1


def test_generator_handles_database_failure_gracefully():
    class _BrokenLogger:
        def log(self, *args, **kwargs):
            return False

    llm = _SpyLLM("Git is a distributed version control system that tracks file changes [1].")
    gen = AnswerGenerator(llm=llm, query_logger=_BrokenLogger())  # type: ignore[arg-type]
    strong = [_chunk("c1", "Git is a distributed version control system that tracks file changes.")]
    res = gen.generate_structured("What is Git?", strong, total_indexed_chunks=50)
    assert not res.abstained
    assert res.verification.status == "verified"
    assert len(res.references) == 1
