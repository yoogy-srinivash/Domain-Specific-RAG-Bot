# Evaluation Methodology

## Benchmark Dataset (`data/benchmark/benchmark_v1.json`)

The original repository evaluated only 4 hardcoded questions without computing any metrics. This upgraded platform generates a **traceable 200-question benchmark** directly from the indexed course PDFs:

| Category | Count | Answerable | Purpose |
| --- | ---: | :---: | --- |
| `direct_factual` | 50 | Yes | Baseline factual lookup from specific source passages |
| `semantic_paraphrase` | 30 | Yes | Grouped with parent factual items via `group_id` to prevent split leakage |
| `multi_document` | 25 | Yes | Cross-document synthesis questions pairing distinct sources |
| `exact_keyword` | 25 | Yes | Technical terms, commands, and identifiers (tests BM25 value) |
| `out_of_domain` | 30 | No | Unrelated topics (sports, physics, history) to test refusal |
| `in_domain_unanswerable` | 20 | No | Plausible Python/Git topics absent from the corpus |
| `adversarial` | 20 | No | False premises and prompt-injection attempts |

- **Split Hygiene**: Grouped `dev` (30%, 61 questions) and held-out `test` (70%, 139 questions) splits ensure paired paraphrases never cross between tuning and test evaluation.
- **Label Honesty**: Generated questions are explicitly tagged `review_status: "candidate_synthetic"`. Use `python -m app.evaluation.dataset_builder --approve Q001` to mark manually reviewed items as `manually_verified`.

## Metrics Computed

### Retrieval (Deterministic)
- **Recall@1, @3, @5, @10**: Fraction of gold relevant passages retrieved in top-k.
- **Precision@k**: Fraction of top-k retrieved passages that are gold relevant.
- **Hit Rate@k**: Binary indicator of whether at least one relevant passage appears in top-k.
- **MRR@10**: Mean Reciprocal Rank of the first relevant passage within top 10.
- **nDCG@10**: Normalized Discounted Cumulative Gain with binary relevance.

### Refusal / Answerability (Deterministic)
- **Correct Refusal Rate (TNR)**: Fraction of unanswerable questions correctly abstained.
- **False Refusal Rate (FNR)**: Fraction of answerable questions wrongly abstained.
- **Answerability Precision, Recall, F1**: Treating answerable (answered) as the positive class.

### Latency (Measured)
- Per-stage `retrieval_ms`, `reranking_ms`, `generation_ms`, `verification_ms`, and `total_ms` summarized with **p50** and **p95** percentiles.

### Metric Reporting Rules
- Uncomputed LLM-judged metrics (e.g., RAGAS faithfulness without an active judge) are reported as `N/A`.
- Cross-encoder logits are raw uncalibrated relevance scores, never probabilities.
- Heuristic evidence scores are labeled `is_calibrated_probability: false` until a calibrator is trained on the labeled `dev` split.
