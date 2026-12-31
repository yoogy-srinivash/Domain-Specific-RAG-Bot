# Domain-Specific Hybrid RAG Platform

An evaluation-driven, hallucination-aware **Hybrid Retrieval-Augmented Generation (RAG)** platform built for local inference without paid APIs. Combines **Dense (ChromaDB) + Sparse (BM25) + Reciprocal Rank Fusion (RRF)** retrieval, **Cross-Encoder reranking**, a **pre-generation evidence gate**, **prompt-injection-hardened generation** via Ollama, and **claim-level citation verification**.

---

## Problem Statement

Naive RAG prototypes suffer from four common failure modes:
1. **Lexical blind spots**: Dense-only retrieval can miss exact technical identifiers, CLI flags (`--amend`), and acronyms.
2. **Unchecked hallucinations**: Passing weak context straight to an LLM produces fluent, ungrounded answers.
3. **Fabricated citations**: Appending every retrieved chunk as a reference hides whether claims are actually supported.
4. **Unverified evaluation**: Small ad-hoc question sets cannot measure retrieval quality, refusal tradeoffs, or latency.

This platform addresses each with modular, testable, locally executable components and deterministic evaluation benchmarks.

---

## Architecture

```mermaid
flowchart LR
    Docs["PDF / TXT / MD"] --> Loader["PyMuPDF & Text Loader"]
    Loader --> Chunker["Structure-Aware Chunker\n(Token-Limit Guard + Stable IDs)"]
    Chunker --> Chroma["ChromaDB\n(all-MiniLM-L6-v2)"]
    Chunker --> BM25["BM25 Index\n(rank-bm25)"]

    Q["User Query"] --> Dense["Dense Retriever (top_k=20)"]
    Q --> Sparse["BM25 Retriever (top_k=20)"]
    Dense --> RRF["Reciprocal Rank Fusion (k=60)"]
    Sparse --> RRF
    RRF --> Rerank["Cross-Encoder Reranker\n(ms-marco-MiniLM-L-6-v2)"]
    Rerank --> Gate{"Pre-Generation\nEvidence Gate"}

    Gate -- "Insufficient" --> Refuse["Structured Refusal\n(LLM Skipped)"]
    Gate -- "Sufficient" --> Prompt["Untrusted-Context Prompt\n(Token-Budgeted)"]
    Prompt --> Ollama["Ollama Local LLM\n(phi3:mini / configurable)"]
    Ollama --> Verify["Claim-Level Citation\nVerifier (+ Optional NLI)"]
    Verify --> API["FastAPI + SSE + React UI"]
    Verify --> DB["SQLAlchemy QueryLog\n(SQLite / MySQL)"]
```

---

## Key Features

- **Centralized Configuration** (`app/config.py`): Pydantic Settings + `.env` for models, retrieval parameters, thresholds, DB DSN, and CORS.
- **Robust Document Ingestion** (`app/ingestion/`): PDF (PyMuPDF), TXT, and Markdown support; heading/page metadata; deterministic `document_id` and `chunk_id`; SHA-256 duplicate detection; embedding token-limit guard; incremental upsert, deletion, reindexing, and ChromaDB/BM25 consistency checks.
- **Hybrid Retrieval & Rank Fusion** (`app/retrieval/`): 5 selectable modes (`dense`, `bm25`, `dense_rerank`, `hybrid`, `hybrid_rerank`), technical-term-preserving BM25 tokenizer, and Reciprocal Rank Fusion:

$$
\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(d)} \quad (k = 60)
$$

- **Cross-Encoder Reranking** (`app/retrieval/reranker.py`): Batched `cross-encoder/ms-marco-MiniLM-L-6-v2` inference on CPU/optional CUDA, near-duplicate passage deduplication, and raw logit preservation (never falsely presented as calibrated probabilities).
- **Pre-Generation Evidence Gate** (`app/confidence/scorer.py`): Combines reranker logit, dense similarity, dense-sparse retriever agreement, score spread, and stopword-filtered query coverage. Short-circuits LLM generation when evidence is weak and distinguishes `no_documents_indexed`, `no_relevant_evidence`, and `insufficient_evidence`.
- **Grounded Generation & Verification** (`app/generation/`, `app/verification/`): Domain-configurable prompts, XML-delimited untrusted context isolation, token budgeting, Ollama streaming with timeouts/retries, inline citation parsing/validation, deterministic claim-support checking (plus opt-in local NLI via `ENABLE_NLI_VERIFIER=true`), bounded regeneration, and used-only reference display.
- **FastAPI Backend & Database** (`app/api/`, `app/logging_db/`): Non-blocking endpoints, SSE streaming, safe file upload validation, request IDs, health/index checks, and resilient SQLAlchemy logging (SQLite default, MySQL supported, privacy redaction toggle).
- **React + Vite + TypeScript Frontend** (`frontend/`): Clean neutral UI with light/dark mode, clickable inline citations, streaming answers, document management, evidence inspector, real evaluation dashboard, and pipeline settings. (Legacy Gradio UI retained in `ui/gradio_app.py`.)
- **Reproducible Evaluation Framework** (`app/evaluation/`): 200-question traceable benchmark (`data/benchmark/benchmark_v1.json`) with grouped `dev`/`test` splits, IR/refusal/latency metrics, JSON/CSV/Markdown exports, and Matplotlib comparison charts.

---

## Measured Benchmark Results

> **Versioning Note:** `benchmark_v1` results are preserved as a historical baseline. During the Stage-2 audit, `benchmark_v1` was found to contain 26 duplicate texts (only 174 unique of 200) and 18 dev/test exact leaks. All calibration and optimization decisions were performed strictly on **`benchmark_v2`** (`200/200` unique, `0` duplicates, `0` dev/test leaks).

### A. Historical Baseline — `benchmark_v1` (`test` split, `n=139`, CPU, legacy index)

| Mode | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Correct Refusal | False Refusal | Ans. F1 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.2697 | 0.3258 | 0.3708 | 0.4213 | 0.3068 | 0.3334 | 0.7800 | 0.6067 | 0.5185 | 13.5 | 16.1 |
| `bm25` | 0.4157 | 0.6348 | 0.6685 | 0.7640 | 0.5333 | 0.5868 | 0.8200 | 0.5393 | 0.5899 | 0.8 | 1.4 |
| `dense_rerank` | 0.3596 | 0.4045 | 0.4045 | 0.4157 | 0.3799 | 0.3887 | 0.9800 | 0.5506 | 0.6154 | 253.2 | 365.8 |
| `hybrid` | 0.3596 | 0.4831 | 0.5562 | 0.6910 | 0.4515 | 0.5074 | 0.3400 | 0.0337 | 0.8269 | 16.4 | 21.0 |
| `hybrid_rerank` | 0.5506 | 0.6798 | 0.7247 | 0.7247 | 0.6225 | 0.6468 | 0.9800 | 0.4607 | 0.6957 | 250.0 | 337.5 |

### B. Evidence Gate Calibration — `benchmark_v2` (tuned on `dev` `n=62` via 5-fold GroupKFold, held-out `test` `n=138`)

| Evidence Gate | Correct Refusal | False Refusal | Ans. Precision | Ans. Recall | Ans. F1 | Brier | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Heuristic default (`t=0.35`) | 0.9184 | 0.3708 | 0.9333 | 0.6292 | 0.7517 | N/A | N/A |
| Heuristic (dev-tuned `t=0.186`) | 0.5714 | 0.0787 | 0.7961 | 0.9213 | 0.8542 | N/A | N/A |
| Cross-encoder logit (`t=-7.37`) | 0.6122 | 0.0562 | 0.8155 | 0.9438 | 0.8750 | N/A | N/A |
| **Logistic Regression (`t=0.52`)** | 0.7347 | **0.0899** | **0.8617** | 0.9101 | **0.8852** | **0.1233** | **0.9358** |
| Calibrated LR (`t=0.56`) | 0.7347 | 0.1461 | 0.8539 | 0.8539 | 0.8539 | 0.1270 | 0.9342 |

### C. Retrieval Optimization — `benchmark_v2` (selected on `dev`, evaluated once on `test`)

- **Selected on `dev`:** `hybrid_rr_k20` (`w_dense=1.0`, `w_bm25=1.0`, `rerank_candidates=20`) — dev `R@5=0.6098`, `MRR@10=0.5142`, `nDCG@10=0.5701`.
- **Weighted RRF without reranking (`w_dense=0.5, w_bm25=1.5`):** dev `MRR@10=0.4398` (vs `0.3761` equal-weight), `p50=57.8 ms`.
- **Held-out `test` (`hybrid_rr_k20`):** `Recall@1=0.2978`, `Recall@3=0.5506`, `Recall@5=0.6124`, `Hit@5=0.6404`, `Recall@10=0.7247`, `Hit@10=0.7865`, `MRR@10=0.4633`, `nDCG@10=0.5144`, `p50=631.5 ms`, `p95=765.7 ms`.
- **End-to-end LLM generation evaluation:** Skipped in this run because Ollama server was offline (`http://127.0.0.1:11434`). Run `python -m app.evaluation.run_evaluation --dataset data/benchmark/benchmark_v2.json --split test --with-llm` after starting `ollama serve`.

Charts and full artifacts are saved in `data/benchmark/results/` (`v1`) and `data/benchmark/results_v2/` (`v2`, including `pr_curve.png`, `calibration_curve.png`, `confusion_matrix.png`, `threshold_table.csv`, `evidence_calibration.json`, and `retrieval_optimization.json`).

---

## Technology Stack

- **Backend**: Python 3.12, FastAPI, Uvicorn, Pydantic Settings, SQLAlchemy
- **Retrieval & ML**: ChromaDB, Sentence Transformers (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`), `rank-bm25`, PyMuPDF
- **Local LLM**: Ollama (`phi3:mini` default; supports any locally pulled model)
- **Database**: SQLite (default local dev) & MySQL (via PyMySQL)
- **Frontend**: React 18, Vite, TypeScript, Tailwind CSS, Lucide Icons (plus legacy Gradio UI)
- **Quality & Ops**: Pytest, Ruff, GitHub Actions CI, Docker Compose

---

## Windows PowerShell Setup

```powershell
# 1. Navigate to repository
cd rag_capstone

# 2. Activate virtual environment (or create one)
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Copy environment configuration
Copy-Item .env.example .env

# 5. Pull local Ollama model (requires Ollama installed)
ollama pull phi3:mini
```

### Ingest Documents & Sync Indexes

```powershell
# Sync BM25 index with existing ChromaDB chunks
python -m app.ingestion.pipeline --sync-bm25

# Verify ChromaDB / BM25 consistency
python -m app.ingestion.pipeline --check

# Ingest all PDF/TXT/MD files in data/raw_pdfs (use --reindex for clean rebuild)
python -m app.ingestion.pipeline --dir data/raw_pdfs
```

### Launch Backend & Frontend

```powershell
# Terminal 1: FastAPI backend
uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: React frontend
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173` (or API OpenAPI docs at `http://127.0.0.1:8000/docs`).

To run the legacy Gradio UI instead:
```powershell
python main.py
```

### Run Evaluation & Tests

```powershell
# Build 200-question benchmark from indexed corpus
python -m app.evaluation.dataset_builder

# Run 5-mode retrieval ablation on held-out test split
python -m app.evaluation.run_evaluation --split test

# Optional: include local Ollama end-to-end sample
python -m app.evaluation.run_evaluation --split test --with-llm --llm-sample-size 12

# Run unit tests & lint
pytest
ruff check app tests
```

---

## Docker Compose

```powershell
docker compose up --build
```

Services bind to `127.0.0.1:8000` (backend) and `127.0.0.1:5173` (frontend) with persistent volumes for ChromaDB and application data.

---

## API Examples

```powershell
# Health & index status
curl http://127.0.0.1:8000/api/v1/health

# Ask a grounded question
curl -X POST http://127.0.0.1:8000/api/v1/query `
  -H "Content-Type: application/json" `
  -d '{"question": "What is Git?", "retrieval_mode": "hybrid_rerank"}'
```

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — System design and architectural tradeoffs
- [docs/evaluation.md](docs/evaluation.md) — Benchmark schema, split hygiene, and metrics
- [docs/limitations.md](docs/limitations.md) — Honest known limitations and constraints
- [docs/interview-preparation.md](docs/interview-preparation.md) — Technical Q&A grounded in this codebase

---

## License

Portfolio/educational project. Verify third-party model and document licenses before redistribution.
