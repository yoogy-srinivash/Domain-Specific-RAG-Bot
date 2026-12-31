"""Structure-aware recursive chunking with stable IDs and embedding token-limit guards."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.ingestion.loader import ExtractedPage
from app.schemas import DocumentChunk


def estimate_tokens(text: str) -> int:
    """Conservative token count estimate (~1.35x word count, bounded by chars/3.5)."""
    words = len(re.findall(r"\S+", text))
    char_est = len(text) / 3.5
    return int(max(words * 1.35, char_est))


def _make_stable_chunk_id(document_id: str, page: int, index: int, content: str) -> str:
    """Deterministic chunk identifier safe for incremental indexing and deduplication."""
    digest = hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{document_id}_p{page}_c{index}_{digest}"


def _enforce_token_limit(text: str, max_tokens: int, overlap_chars: int = 80) -> list[str]:
    """Split a chunk further if its estimated token count exceeds the embedding model's limit."""
    if estimate_tokens(text) <= max_tokens:
        return [text]

    # Convert max_tokens conservatively to characters (~2.8 chars/token for technical text)
    safe_char_size = max(120, int(max_tokens * 2.8))
    safe_overlap = min(overlap_chars, safe_char_size // 4)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=safe_char_size,
        chunk_overlap=safe_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    parts = [p.strip() for p in splitter.split_text(text) if p.strip()]
    return parts if parts else [text[:safe_char_size]]


def chunk_documents(
    pages: Iterable[ExtractedPage],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    max_tokens: Optional[int] = None,
) -> list[DocumentChunk]:
    """Split extracted pages into metadata-rich chunks without silent embedding truncation."""
    settings = get_settings()
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    token_limit = max_tokens if max_tokens is not None else settings.embedding_max_tokens

    # Never let chunk_size trivially exceed the token limit
    max_chars_for_tokens = max(160, int(token_limit * 3.0))
    effective_size = min(size, max_chars_for_tokens)
    effective_overlap = min(overlap, effective_size // 3)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=effective_size,
        chunk_overlap=effective_overlap,
        separators=["\n\n\n", "\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )

    chunks: list[DocumentChunk] = []
    seen_hashes: set[str] = set()

    for page in pages:
        raw_text = (page.content or "").strip()
        if not raw_text:
            continue

        raw_pieces = splitter.split_text(raw_text)
        bounded_pieces: list[str] = []
        for piece in raw_pieces:
            piece = piece.strip()
            if not piece:
                continue
            bounded_pieces.extend(_enforce_token_limit(piece, token_limit, effective_overlap))

        for local_idx, piece in enumerate(bounded_pieces):
            chunk_hash = hashlib.sha256(
                f"{page.document_id}|{page.page}|{piece}".encode("utf-8", errors="ignore")
            ).hexdigest()
            if chunk_hash in seen_hashes:
                continue
            seen_hashes.add(chunk_hash)

            chunk_id = _make_stable_chunk_id(page.document_id, page.page, local_idx, piece)
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=page.document_id,
                    content=piece,
                    source=page.source,
                    page=page.page,
                    section_heading=page.section_heading,
                    content_hash=page.content_hash,
                    ingestion_timestamp=page.ingestion_timestamp,
                    extra_metadata={
                        **page.extra_metadata,
                        "total_pages": page.total_pages,
                        "estimated_tokens": estimate_tokens(piece),
                    },
                )
            )

    return chunks
