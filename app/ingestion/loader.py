"""Robust document loading and text extraction for PDF, TXT, and Markdown files."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.logging_config import get_logger

logger = get_logger("ingestion.loader")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

_HEADING_MD_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][^\n]{2,80})$")


@dataclass
class ExtractedPage:
    """Extracted text and structural metadata for a single page or logical section."""

    document_id: str
    source: str
    page: int
    content: str
    content_hash: str
    section_heading: str = ""
    total_pages: int = 1
    ingestion_timestamp: str = ""
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def compute_sha256(text_or_bytes: str | bytes) -> str:
    """Return hex SHA-256 digest."""
    data = text_or_bytes.encode("utf-8", errors="ignore") if isinstance(text_or_bytes, str) else text_or_bytes
    return hashlib.sha256(data).hexdigest()


def make_document_id(source: str, file_hash: str) -> str:
    """Generate a deterministic, filesystem-safe document identifier."""
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(source).stem).strip("_").lower()[:40]
    return f"doc_{safe_stem}_{file_hash[:12]}"


def _detect_heading_from_text(text: str) -> str:
    """Best-effort heading detection from the first few non-empty lines."""
    for raw_line in text.splitlines()[:8]:
        line = raw_line.strip()
        if not line:
            continue
        md_match = _HEADING_MD_RE.match(line)
        if md_match:
            return md_match.group(2).strip()[:120]
        if _NUMBERED_HEADING_RE.match(line):
            return line[:120]
        # Short title-like line without trailing period
        if 3 <= len(line) <= 72 and not line.endswith((".", ",", ";", ":")) and len(line.split()) <= 10:
            if line[0].isupper():
                return line
    return ""


def _load_pdf_pymupdf(file_path: Path, file_hash: str, timestamp: str) -> list[ExtractedPage]:
    """Extract PDF pages with PyMuPDF, preserving headings when font info is available."""
    import fitz  # PyMuPDF

    source = file_path.name
    doc_id = make_document_id(source, file_hash)
    pages: list[ExtractedPage] = []

    with fitz.open(str(file_path)) as pdf:
        total_pages = len(pdf)
        if total_pages == 0:
            logger.warning("PDF has 0 pages: %s", source)
            return []

        last_heading = ""
        for page_index in range(total_pages):
            page = pdf.load_page(page_index)
            text = (page.get_text("text") or "").strip()
            if not text:
                continue

            heading = _extract_pdf_heading(page) or _detect_heading_from_text(text) or last_heading
            if heading:
                last_heading = heading

            pages.append(
                ExtractedPage(
                    document_id=doc_id,
                    source=source,
                    page=page_index + 1,
                    content=text,
                    content_hash=file_hash,
                    section_heading=heading,
                    total_pages=total_pages,
                    ingestion_timestamp=timestamp,
                    extra_metadata={"file_type": "pdf"},
                )
            )
    return pages


def _extract_pdf_heading(page: Any) -> str:
    """Detect the largest prominent line on a PyMuPDF page as a section heading."""
    try:
        data = page.get_text("dict")
        sizes: list[tuple[float, str]] = []
        body_sizes: list[float] = []
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                line_text = "".join(s.get("text", "") for s in spans).strip()
                max_size = max(float(s.get("size", 0.0)) for s in spans)
                if len(line_text) >= 3:
                    body_sizes.append(max_size)
                if 3 <= len(line_text) <= 90 and not line_text.endswith("."):
                    sizes.append((max_size, line_text))
        if not sizes or not body_sizes:
            return ""
        median_size = sorted(body_sizes)[len(body_sizes) // 2]
        top_size, top_text = max(sizes, key=lambda x: x[0])
        if top_size >= median_size * 1.15:
            return top_text[:120]
    except Exception:
        return ""
    return ""


def _load_markdown(file_path: Path, file_hash: str, timestamp: str) -> list[ExtractedPage]:
    """Extract Markdown sections split by top-level headings, preserving heading metadata."""
    text = file_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        logger.warning("Empty Markdown file: %s", file_path.name)
        return []

    source = file_path.name
    doc_id = make_document_id(source, file_hash)
    sections: list[tuple[str, str]] = []
    current_heading = file_path.stem
    buffer: list[str] = []

    for line in text.splitlines():
        match = _HEADING_MD_RE.match(line.strip())
        if match and len(match.group(1)) <= 2:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_heading, body))
                buffer = []
            current_heading = match.group(2).strip()[:120]
            buffer.append(line)
        else:
            buffer.append(line)
    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_heading, body))

    total = len(sections) or 1
    return [
        ExtractedPage(
            document_id=doc_id,
            source=source,
            page=i + 1,
            content=body,
            content_hash=file_hash,
            section_heading=heading,
            total_pages=total,
            ingestion_timestamp=timestamp,
            extra_metadata={"file_type": "md"},
        )
        for i, (heading, body) in enumerate(sections)
    ]


def _load_txt(file_path: Path, file_hash: str, timestamp: str) -> list[ExtractedPage]:
    """Extract plain text files with basic heading detection."""
    text = file_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        logger.warning("Empty TXT file: %s", file_path.name)
        return []

    source = file_path.name
    doc_id = make_document_id(source, file_hash)
    heading = _detect_heading_from_text(text) or file_path.stem
    return [
        ExtractedPage(
            document_id=doc_id,
            source=source,
            page=1,
            content=text,
            content_hash=file_hash,
            section_heading=heading,
            total_pages=1,
            ingestion_timestamp=timestamp,
            extra_metadata={"file_type": "txt"},
        )
    ]


def load_file(file_path: str | Path) -> list[ExtractedPage]:
    """Load a single PDF, TXT, or Markdown file safely with metadata."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        logger.warning("Skipping empty file (0 bytes): %s", path.name)
        return []

    file_hash = compute_sha256(raw_bytes)
    timestamp = datetime.now(timezone.utc).isoformat()

    try:
        if ext == ".pdf":
            return _load_pdf_pymupdf(path, file_hash, timestamp)
        if ext == ".md":
            return _load_markdown(path, file_hash, timestamp)
        return _load_txt(path, file_hash, timestamp)
    except Exception as exc:
        logger.error("Failed to extract text from %s: %s", path.name, exc)
        raise RuntimeError(f"Extraction failed for {path.name}: {exc}") from exc


def load_documents(data_path: str | Path) -> list[ExtractedPage]:
    """Load all supported files from a directory, skipping corrupted or empty ones with logging."""
    root = Path(data_path)
    if not root.exists():
        logger.warning("Data directory does not exist: %s", root)
        return []

    pages: list[ExtractedPage] = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            loaded = load_file(path)
            if not loaded:
                logger.warning("No extractable text found in %s", path.name)
                continue
            pages.extend(loaded)
            logger.info("Loaded %s (%d pages/sections)", path.name, len(loaded))
        except Exception as exc:
            logger.error("Skipping %s due to extraction error: %s", path.name, exc)
    return pages


def load_pdfs(data_path: str) -> list[ExtractedPage]:
    """Backward-compatible alias for loading documents from a directory."""
    return load_documents(data_path)
