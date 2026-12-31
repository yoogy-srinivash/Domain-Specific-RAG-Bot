"""Claim-level citation parsing, validation, and optional local NLI support verification."""

from __future__ import annotations

import re
from typing import Any, Optional

from app.config import get_settings
from app.logging_config import get_logger
from app.schemas import ClaimVerification, RetrievedChunk, VerificationReport, VerificationStatus

logger = get_logger("verification.verifier")

# Matches [1], [1, 2], [Source 1], [Source 1, 2], [Source 5, page=17], [1, page 17]
_CITATION_GROUP_RE = re.compile(
    r"\[(?:sources?\s+)?(\d+(?:\s*,\s*\d+)*)(?:\s*,\s*pages?\s*[=:]?\s*\d+)?\]",
    re.IGNORECASE,
)
# Matches verbose wrappers like ([Source 5], page=17), ([Source 1][1]), (Source 5, p. 17)
_VERBOSE_CITE_WRAPPER_RE = re.compile(
    r"\(\s*(?:\[?\s*sources?\s+(\d+)\s*\]?)(?:\s*\[\s*\1\s*\])?(?:\s*,\s*p(?:age)?s?\.?\s*[=:]?\s*\d+)?\s*\)",
    re.IGNORECASE,
)
_SOURCE_BRACKET_RE = re.compile(
    r"\[\s*sources?\s+(\d+(?:\s*,\s*\d+)*)(?:\s*,\s*p(?:age)?s?\.?\s*[=:]?\s*\d+)?\s*\]",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[\"`*#])|\n+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "and", "or", "but", "if", "then", "than", "that", "this", "these", "those",
    "it", "its", "they", "them", "their", "we", "you", "your", "can", "may",
    "will", "would", "should", "could", "also", "such", "which", "who",
}


def normalize_inline_citations(text: str) -> str:
    """Normalize verbose LLM citations like ([Source 5], page=17) or ([Source 1][1]) into clean [5] / [1]."""
    if not text:
        return ""
    out = _VERBOSE_CITE_WRAPPER_RE.sub(lambda m: f"[{m.group(1)}]", text)
    out = _SOURCE_BRACKET_RE.sub(
        lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",") if n.strip().isdigit()),
        out,
    )
    # Collapse duplicate adjacent identical citations like [1][1] -> [1]
    out = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", out)
    # Clean extra space before punctuation left by stripping verbose citations
    out = re.sub(r"\s+([.,;:])", r"\1", out)
    return out.strip()


def extract_claims(answer: str) -> list[str]:
    """Split an answer into non-trivial candidate factual claim statements."""
    if not answer or not answer.strip():
        return []
    main_body = re.split(r"\n\s*(?:References|Sources)\s*:\s*\n", answer, maxsplit=1)[0]
    raw_parts = _SENTENCE_SPLIT_RE.split(main_body.strip())
    claims: list[str] = []
    for part in raw_parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        # Skip pure markdown headings
        if cleaned.startswith("#"):
            continue
        cleaned_no_cite = _CITATION_GROUP_RE.sub("", cleaned).strip(" -*#\t")
        if len(cleaned_no_cite.split()) < 4:
            continue
        claims.append(cleaned)
    return claims


def parse_citation_indices(text: str) -> list[int]:
    """Extract sorted unique 1-based citation numbers from [1], [1, 2], [Source 5], ([Source 5], page=17)."""
    if not text:
        return []
    normalized = normalize_inline_citations(text)
    found: set[int] = set()
    for match in _CITATION_GROUP_RE.findall(normalized):
        for num in match.split(","):
            num = num.strip()
            if num.isdigit():
                found.add(int(num))
    return sorted(found)


def _content_words(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-zA-Z0-9_.-]+", (text or "").lower())
        if len(t) > 1 and t not in _STOPWORDS
    }


def _deterministic_support_score(claim: str, passage: str) -> float:
    """Compute conservative lexical precision of a claim against a cited passage."""
    claim_clean = _CITATION_GROUP_RE.sub("", claim)
    c_words = _content_words(claim_clean)
    if not c_words:
        return 0.0
    p_words = _content_words(passage)
    overlap = len(c_words & p_words)
    return overlap / len(c_words)


class CitationVerifier:
    """Verifies inline citations and claim-level support against retrieved passages.

    Always runs deterministic citation validation. When `enable_nli=True`, loads
    a lightweight local NLI cross-encoder to score semantic entailment.
    NOTE: NLI entailment does NOT guarantee absolute factual correctness.
    """

    def __init__(
        self,
        enable_nli: Optional[bool] = None,
        nli_model_name: Optional[str] = None,
        entailment_threshold: Optional[float] = None,
        deterministic_threshold: float = 0.35,
        device: Optional[str] = None,
        nli_model: Any = None,
    ):
        settings = get_settings()
        self.enable_nli = settings.enable_nli_verifier if enable_nli is None else enable_nli
        self.nli_model_name = nli_model_name or settings.nli_model_name
        self.entailment_threshold = (
            entailment_threshold
            if entailment_threshold is not None
            else settings.nli_entailment_threshold
        )
        self.deterministic_threshold = deterministic_threshold
        self.device = device or settings.resolve_device()
        self._nli_model = nli_model
        self._entailment_idx: Optional[int] = None
        self._nli_load_failed = False

    def _ensure_nli_model(self) -> bool:
        if not self.enable_nli or self._nli_load_failed:
            return False
        if self._nli_model is not None:
            if self._entailment_idx is None:
                self._entailment_idx = self._resolve_entailment_index()
            return True
        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading NLI model '%s' on '%s'", self.nli_model_name, self.device)
            self._nli_model = CrossEncoder(self.nli_model_name, device=self.device)
            self._entailment_idx = self._resolve_entailment_index()
            return True
        except Exception as exc:
            logger.warning("NLI verifier unavailable, falling back to deterministic checks: %s", exc)
            self._nli_load_failed = True
            return False

    def _resolve_entailment_index(self) -> int:
        """Read the actual id2label mapping from the model config instead of hardcoding."""
        try:
            id2label = getattr(getattr(self._nli_model, "model", None), "config", None)
            mapping = getattr(id2label, "id2label", None) or {}
            for idx, label in mapping.items():
                if "entail" in str(label).lower():
                    return int(idx)
        except Exception:
            pass
        return 1  # Common default for 3-class NLI models

    def _nli_entailment_score(self, premise: str, hypothesis: str) -> float:
        import numpy as np

        logits = self._nli_model.predict([(premise, hypothesis)], show_progress_bar=False)[0]
        arr = np.asarray(logits, dtype=float)
        if arr.ndim == 0:
            return float(1.0 / (1.0 + np.exp(-arr)))
        exp = np.exp(arr - np.max(arr))
        probs = exp / np.sum(exp)
        idx = self._entailment_idx if self._entailment_idx is not None else 1
        idx = min(idx, len(probs) - 1)
        return float(probs[idx])

    def verify(
        self,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> VerificationReport:
        """Verify citations and claims in `answer` against 1-based indexed `chunks`."""
        if not answer or not answer.strip():
            return VerificationReport(
                status="abstained",
                citation_validity_rate=0.0,
                claim_support_rate=0.0,
                unsupported_claim_count=0,
                total_claims=0,
                nli_available=False,
            )

        claims_text = extract_claims(answer)
        if not claims_text:
            used = [i for i in parse_citation_indices(answer) if 1 <= i <= len(chunks)]
            return VerificationReport(
                status="unverified",
                citation_validity_rate=1.0 if used else 0.0,
                claim_support_rate=0.0,
                unsupported_claim_count=0,
                total_claims=0,
                used_citation_indices=used,
                nli_available=False,
            )

        nli_ready = self._ensure_nli_model()
        total_citations = 0
        valid_citations_count = 0
        supported_claims = 0
        used_indices: set[int] = set()
        claim_results: list[ClaimVerification] = []

        for claim in claims_text:
            cited = parse_citation_indices(claim)
            valid = [i for i in cited if 1 <= i <= len(chunks)]
            invalid = [i for i in cited if i < 1 or i > len(chunks)]
            total_citations += len(cited)
            valid_citations_count += len(valid)
            used_indices.update(valid)

            # Evaluate against cited passages; if none cited, check all retrieved passages
            # (still marks missing inline citation separately via invalid/missing citations)
            candidate_indices = valid if valid else list(range(1, len(chunks) + 1))
            best_score = 0.0
            supporting_sources: list[dict[str, Any]] = []
            method: str = "nli" if nli_ready else "deterministic_overlap"

            claim_no_cite = _CITATION_GROUP_RE.sub("", claim).strip()
            for idx in candidate_indices:
                ch = chunks[idx - 1]
                if nli_ready:
                    try:
                        sc = self._nli_entailment_score(ch.content, claim_no_cite)
                        thresh = self.entailment_threshold
                    except Exception:
                        sc = _deterministic_support_score(claim_no_cite, ch.content)
                        thresh = self.deterministic_threshold
                        method = "deterministic_overlap"
                else:
                    sc = _deterministic_support_score(claim_no_cite, ch.content)
                    thresh = self.deterministic_threshold

                if sc > best_score:
                    best_score = sc
                if sc >= thresh and idx in valid:
                    supporting_sources.append(
                        {
                            "index": idx,
                            "source": ch.source,
                            "page": ch.page,
                            "chunk_id": ch.chunk_id,
                            "excerpt": ch.content[:220],
                        }
                    )

            threshold_used = self.entailment_threshold if method == "nli" else self.deterministic_threshold
            # Require valid citation OR strong support when no citation is present
            supported = bool(valid) and best_score >= threshold_used
            if supported:
                supported_claims += 1

            claim_results.append(
                ClaimVerification(
                    claim=claim,
                    cited_indices=cited,
                    valid_citations=valid,
                    invalid_citations=invalid,
                    supported=supported,
                    support_method=method,  # type: ignore[arg-type]
                    support_score=best_score,
                    supporting_sources=supporting_sources,
                )
            )

        total_c = len(claim_results)
        unsupported_count = total_c - supported_claims
        cite_validity = (valid_citations_count / total_citations) if total_citations > 0 else 0.0
        support_rate = supported_claims / total_c if total_c > 0 else 0.0

        status: VerificationStatus
        if unsupported_count == 0 and total_citations > 0 and cite_validity == 1.0:
            status = "verified"
        elif supported_claims > 0:
            status = "partially_supported"
        else:
            status = "unsupported"

        return VerificationReport(
            status=status,
            citation_validity_rate=cite_validity,
            claim_support_rate=support_rate,
            unsupported_claim_count=unsupported_count,
            total_claims=total_c,
            used_citation_indices=sorted(used_indices),
            claims=claim_results,
            nli_available=nli_ready,
        )

    @staticmethod
    def build_used_references(
        chunks: list[RetrievedChunk],
        used_indices: list[int],
    ) -> list[dict[str, Any]]:
        """Build reference entries ONLY for citations actually used in the answer."""
        refs: list[dict[str, Any]] = []
        for idx in sorted(set(used_indices)):
            if 1 <= idx <= len(chunks):
                ch = chunks[idx - 1]
                refs.append(
                    {
                        "index": idx,
                        "chunk_id": ch.chunk_id,
                        "document_id": ch.document_id,
                        "source": ch.source,
                        "page": ch.page,
                        "section_heading": ch.section_heading,
                        "excerpt": ch.content[:280].strip(),
                        "dense_score": ch.dense_score,
                        "bm25_score": ch.bm25_score,
                        "rrf_score": ch.rrf_score,
                        "reranker_score": ch.reranker_score,
                    }
                )
        return refs

    @staticmethod
    def prune_unsupported_claims(report: VerificationReport) -> str:
        """Keep only supported claims to reduce hallucination risk."""
        supported = [c.claim for c in report.claims if c.supported]
        return " ".join(supported).strip()
