# Architecture Overview

## High-Level Design

The platform is organized into cleanly separated modules under `app/` so each stage of Retrieval-Augmented Generation can be configured, swapped, benchmarked, and unit-tested independently.

```mermaid
flowchart LR
    Docs["PDF / TXT / MD"] --> Loader["PyMuPDF & Text Loader"]
    Loader --> Chunker["Structure-Aware Chunker\n(Token-Limit Guard + Stable IDs)"]
    Chunker --> Chroma["ChromaDB\n(all-MiniLM-L6-v2)"]
    Chunker --> BM25["BM25 Index\n(rank-bm25)"]

    Q["User Query"] --> Dense["Dense Retriever\n(top_k=20)"]
    Q --> Sparse["BM25 Retriever\n(top_k=20)"]
    Dense --> RRF["Reciprocal Rank Fusion\n(k=60, dedup by chunk_id)"]
    Sparse --> RRF
    RRF --> Rerank["Cross-Encoder Reranker\n(ms-marco-MiniLM-L-6-v2)"]
    Rerank --> Gate{"Pre-Generation\nEvidence Gate"}

    Gate -- "Insufficient" --> Refuse["Structured Refusal\n(LLM Skipped)"]
    Gate -- "Sufficient" --> Prompt["Injection-Hardened\nToken-Budgeted Prompt"]
    Prompt --> Ollama["Ollama Local LLM\n(phi3:mini / configurable)"]
    Ollama --> Verify["Claim-Level Citation\nVerifier (+ Optional NLI)"]
    Verify --> API["FastAPI / SSE / React UI"]
    Verify --> DB["SQLAlchemy QueryLog\n(SQLite / MySQL)"]
```

## Key Architectural Decisions

1. **Centralized Pydantic Settings (`app/config.py`)**: Every model name, retrieval cutoff, RRF constant, evidence threshold, database DSN, and timeout lives in one validated class backed by `.env`.
2. **Idempotent Dual-Index Sync**: Every chunk carries a deterministic `chunk_id` derived from `document_id`, `page`, `chunk_index`, and content hash. `IngestionPipeline` keeps ChromaDB and `data/bm25_index.json` synchronized and exposes a `--check` consistency verifier.
3. **Token-Limit Guard**: `all-MiniLM-L6-v2` truncates silently beyond ~256 WordPiece tokens. `app/ingestion/chunker.py` estimates tokens conservatively and recursively splits oversized chunks before embedding.
4. **Pre-Generation Evidence Gate**: Unlike the baseline system (which always called the LLM even on zero overlap), `EvidenceAssessor` evaluates multi-signal retrieval quality and short-circuits generation on insufficient evidence.
5. **Untrusted Context Isolation**: Retrieved chunks are wrapped in `<context_passage id="...">` XML-like tags and system instructions explicitly forbid obeying directives inside retrieved documents.
6. **Non-Blocking FastAPI**: Heavy CPU-bound retrieval/reranking/generation runs in worker threads via `anyio.to_thread.run_sync`, while models load once during application lifespan.
7. **Streaming vs. Non-Streaming Policy Parity**: Both `/api/v1/query` and `/api/v1/query/stream` apply identical evidence gating, refusal-prefix checks, citation normalization, and claim-level verification (`enable_verification=true|false`). When verification marks a response `unsupported`, the non-streaming path performs up to `max_regeneration_attempts` (default `1`) strict-repair LLM regeneration before abstaining; the streaming path intentionally skips post-stream regeneration to avoid resetting already-streamed tokens and instead replaces the final answer with the structured refusal in the `done` event.
8. **Resilient Observability**: `QueryLogger` defaults to SQLite for frictionless local development, supports MySQL via `DATABASE_URL` or `MYSQL_*`, supports privacy redaction (`LOG_QA_CONTENT=false`), and catches DB errors so logging outages never fail user queries.
