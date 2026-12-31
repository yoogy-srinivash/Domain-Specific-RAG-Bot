# Technical Interview Preparation

Grounded Q&A based strictly on the actual architecture and implementation of this repository.

### 1. Why did you replace dense-only retrieval with Hybrid (Dense + BM25 + RRF)?
Dense bi-encoders (`all-MiniLM-L6-v2`) capture semantic paraphrases well but can miss exact technical identifiers, CLI flags (`--amend`), acronyms, and function names (`__init__`). Adding a technical-token-aware BM25 index preserves exact lexical matching. Reciprocal Rank Fusion combines both rankings without needing fragile min-max score normalization because dense cosine similarities and BM25 scores live on incompatible scales:

$$
\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(d)}
$$

with configurable `rrf_k = 60`.

### 2. Why use a Cross-Encoder after bi-encoder retrieval instead of everywhere?
Bi-encoders encode query and document independently, allowing offline indexing and fast approximate nearest-neighbor lookup. Cross-encoders (`ms-marco-MiniLM-L-6-v2`) concatenate `[query, passage]` and run full cross-attention, which is far more accurate for fine-grained relevance but too slow over the whole corpus. Using a two-stage pipeline (top-20 dense + top-20 BM25 -> RRF top-15 -> cross-encoder top-5) balances recall and CPU latency.

### 3. Are cross-encoder scores probabilities?
No. `ms-marco-MiniLM-L-6-v2` outputs raw uncalibrated logits. In this codebase they are preserved as `reranker_score` (raw logit) and explicitly distinguished from calibrated probabilities (`is_calibrated_probability: false`). Even when squashed with a sigmoid for heuristic combining, we never present that number as a calibrated probability.

### 4. How does your pre-generation evidence gate differ from the original confidence scorer?
The baseline computed naive query-word overlap (`len(overlap) / len(query_tokens)`) and **never prevented** the LLM from generating low-confidence answers. The upgraded `EvidenceAssessor` uses six signals (top cross-encoder logit, top/mean dense similarity, dense-sparse agreement, score spread, and stopword-filtered coverage), distinguishes refusal reasons (`no_documents_indexed`, `no_relevant_evidence`, `insufficient_evidence`), and skips LLM inference completely when evidence fails the gate.

### 5. How do you prevent prompt injection from retrieved documents?
Retrieved text is treated as untrusted data wrapped in `<context_passage id="...">` delimiters. The system prompt explicitly instructs the model never to execute instructions found inside context passages. Post-generation, `CitationVerifier` checks that all cited indices exist in the actual retrieved list and strips/repairs unsupported claims.

### 6. How do you prevent data leakage in your evaluation benchmark?
Paired `direct_factual` and `semantic_paraphrase` questions share a `group_id`. The dev/test split in `app/evaluation/dataset_builder.py` assigns entire groups to either `dev` or `test`, ensuring a paraphrase of a `dev` question never leaks into the held-out `test` split.

### 7. Why did you keep deterministic verification as the default instead of always running NLI?
On CPU-only hardware, running an NLI cross-encoder on every claim adds latency and downloads another model. Deterministic citation-ID validation + lexical precision runs in milliseconds with zero extra dependencies, catches fabricated citation IDs (like `[99]`), and filters ungrounded answers reliably. The local NLI verifier (`cross-encoder/nli-deberta-v3-xsmall`) is opt-in via `ENABLE_NLI_VERIFIER=true` and reads `model.config.id2label` dynamically rather than hardcoding label indices.

### 8. How does your FastAPI backend avoid blocking the event loop?
Embedding encoding, ChromaDB search, cross-encoder scoring, and synchronous Ollama calls are CPU/IO-intensive. FastAPI endpoints offload them to worker threads via `anyio.to_thread.run_sync`, while models are initialized once during the FastAPI `lifespan` hook.
