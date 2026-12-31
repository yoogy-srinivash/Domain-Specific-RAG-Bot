"""Sparse BM25 retrieval using rank-bm25 with a technical-term-preserving tokenizer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from app.logging_config import get_logger
from app.schemas import RetrievedChunk

logger = get_logger("retrieval.bm25")

# Preserves acronyms, snake_case, kebab-case, CLI flags (--flag), dot.names, and dunders (__init__)
_TECH_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*|--[a-zA-Z0-9-]+|__[a-zA-Z0-9_]+__")


def tokenize_technical(text: str) -> list[str]:
    """Tokenize text while preserving code identifiers, acronyms, commands, and flags."""
    if not text:
        return []
    tokens = []
    for match in _TECH_TOKEN_RE.findall(text.lower()):
        tokens.append(match)
        # Also index sub-parts of snake_case / kebab-case / dot.path identifiers
        if any(sep in match for sep in ("_", "-", ".")):
            sub_parts = [p for p in re.split(r"[_.-]+", match) if len(p) > 1]
            if len(sub_parts) > 1:
                tokens.extend(sub_parts)
    return tokens


class BM25Retriever:
    """BM25 sparse retriever synchronized with ChromaDB via stable chunk IDs."""

    def __init__(self, index_path: Optional[str | Path] = None):
        self.index_path = Path(index_path) if index_path else None
        self._corpus: list[dict[str, Any]] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: Optional[BM25Okapi] = None

        if self.index_path and self.index_path.exists():
            self.load()

    @property
    def chunk_ids(self) -> list[str]:
        return [item["chunk_id"] for item in self._corpus]

    def __len__(self) -> int:
        return len(self._corpus)

    def build_index(self, chunks: list[dict[str, Any]]) -> None:
        """Build an in-memory BM25Okapi index from a list of chunk dictionaries."""
        self._corpus = [
            {
                "chunk_id": str(c["chunk_id"]),
                "document_id": str(c.get("document_id") or c.get("source") or "unknown"),
                "source": str(c.get("source") or "unknown"),
                "page": int(c.get("page", 1)) if str(c.get("page", "")).isdigit() else 1,
                "section_heading": str(c.get("section_heading") or ""),
                "content": str(c.get("content") or ""),
                "metadata": dict(c.get("metadata") or {}),
            }
            for c in chunks
            if (c.get("content") or "").strip()
        ]
        # Combine heading + content for BM25 indexing so headings boost exact matches
        self._tokenized_corpus = [
            tokenize_technical(f"{item['section_heading']} {item['content']}")
            for item in self._corpus
        ]
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def save(self, path: Optional[str | Path] = None) -> None:
        target = Path(path) if path else self.index_path
        if not target:
            raise ValueError("No index_path configured for BM25Retriever.save()")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"corpus": self._corpus}
        target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self, path: Optional[str | Path] = None) -> bool:
        target = Path(path) if path else self.index_path
        if not target or not target.exists():
            return False
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
            corpus = payload.get("corpus", [])
            self.build_index(corpus)
            logger.info("Loaded BM25 index with %d chunks from %s", len(self._corpus), target)
            return True
        except Exception as exc:
            logger.warning("Failed to load BM25 index from %s: %s", target, exc)
            return False

    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        source_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """Return top-k BM25 matches with raw scores and 1-based sparse ranks."""
        if not query or not query.strip() or not self._bm25 or not self._corpus:
            return []

        query_tokens = tokenize_technical(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        q_set = set(query_tokens)
        scored_rows: list[tuple[float, int, int]] = []
        for idx, raw_score in enumerate(scores):
            s = float(raw_score)
            overlap = len(q_set.intersection(self._tokenized_corpus[idx]))
            # Skip non-matching docs; still allow exact matches on tiny corpora (N<=3) where BM25Okapi IDF can be 0
            if s <= 0.0 and overlap == 0:
                continue
            scored_rows.append((s, overlap, idx))

        scored_rows.sort(key=lambda x: (x[0], x[1]), reverse=True)

        results: list[RetrievedChunk] = []
        rank = 0
        for score, _overlap, idx in scored_rows:
            item = self._corpus[idx]
            if source_filter and item["source"] != source_filter:
                continue
            rank += 1
            results.append(
                RetrievedChunk(
                    chunk_id=item["chunk_id"],
                    document_id=item["document_id"],
                    content=item["content"],
                    source=item["source"],
                    page=item["page"],
                    section_heading=item["section_heading"],
                    bm25_score=score,
                    bm25_rank=rank,
                    metadata=item["metadata"],
                )
            )
            if len(results) >= top_k:
                break

        return results
