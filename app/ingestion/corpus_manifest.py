"""Reproducible benchmark corpus manifest recording URLs, versions, licenses, and SHA-256 hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import get_settings

# Publicly available, permissively licensed technical documentation candidates
# (fetched on demand — never committed without redistribution permission).
PUBLIC_DOC_CATALOG: list[dict[str, str]] = [
    {
        "filename": "python_glossary.md",
        "source_url": "https://docs.python.org/3/glossary.html",
        "version": "Python 3.12",
        "license": "PSF-2.0",
        "redistribution": "allowed_with_attribution",
        "notes": "Official Python Glossary",
    },
    {
        "filename": "git_book_intro.md",
        "source_url": "https://git-scm.com/book/en/v2",
        "version": "Pro Git 2nd Edition",
        "license": "CC-BY-NC-SA-3.0",
        "redistribution": "non_commercial_with_attribution",
        "notes": "Pro Git documentation",
    },
    {
        "filename": "fastapi_tutorial.md",
        "source_url": "https://fastapi.tiangolo.com/tutorial/",
        "version": "latest",
        "license": "MIT",
        "redistribution": "allowed_with_attribution",
        "notes": "FastAPI official tutorial",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def build_manifest(
    corpus_dir: Optional[str | Path] = None,
    output_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Scan isolated benchmark corpus directory and write a versioned manifest JSON."""
    settings = get_settings()
    c_dir = Path(corpus_dir or settings.benchmark_corpus_dir)
    out = Path(output_path or (settings.benchmark_dir / "corpus_manifest.json"))
    out.parent.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    if c_dir.exists():
        for f in sorted(c_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() not in {".pdf", ".txt", ".md"}:
                continue
            entries.append(
                {
                    "filename": f.name,
                    "size_bytes": f.stat().st_size,
                    "sha256": sha256_file(f),
                    "source_url": "local_course_material",
                    "version": "v1",
                    "license": "user_provided_course_notes",
                    "redistribution_permission": "verify_before_public_redistribution",
                }
            )

    manifest = {
        "manifest_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_dir": str(c_dir),
        "document_count": len(entries),
        "documents": entries,
        "recommended_public_expansion_catalog": PUBLIC_DOC_CATALOG,
        "expansion_target": "20-50 documents / 1,000-5,000 chunks from permissively licensed docs",
    }
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible benchmark corpus manifest")
    parser.add_argument("--corpus-dir", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    m = build_manifest(corpus_dir=args.corpus_dir, output_path=args.output)
    print({"document_count": m["document_count"], "documents": [d["filename"] for d in m["documents"]]})


if __name__ == "__main__":
    main()
