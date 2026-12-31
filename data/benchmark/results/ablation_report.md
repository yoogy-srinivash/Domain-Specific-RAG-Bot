# Ablation Benchmark Report

- **Date (UTC):** 2026-12-31T08:43:22.481274+00:00
- **Dataset:** `benchmark_v1` (split: `test`, n=139)
- **Review Status:** `candidate_synthetic`
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Reranker Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Device:** `cpu`

> **Metric Honesty Note:** All values below are deterministic measurements executed directly against the indexed corpus. Uncomputed LLM-judged metrics are reported as N/A.

| Mode | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Correct Refusal | False Refusal | Ans. F1 | Latency p50 (ms) | Latency p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.2697 | 0.3258 | 0.3708 | 0.4213 | 0.3068 | 0.3334 | 0.7800 | 0.6067 | 0.5185 | 13.5 | 16.1 |
| `bm25` | 0.4157 | 0.6348 | 0.6685 | 0.7640 | 0.5333 | 0.5868 | 0.8200 | 0.5393 | 0.5899 | 0.8 | 1.4 |
| `dense_rerank` | 0.3596 | 0.4045 | 0.4045 | 0.4157 | 0.3799 | 0.3887 | 0.9800 | 0.5506 | 0.6154 | 253.2 | 365.8 |
| `hybrid` | 0.3596 | 0.4831 | 0.5562 | 0.6910 | 0.4515 | 0.5074 | 0.3400 | 0.0337 | 0.8269 | 16.4 | 21.0 |
| `hybrid_rerank` | 0.5506 | 0.6798 | 0.7247 | 0.7247 | 0.6225 | 0.6468 | 0.9800 | 0.4607 | 0.6957 | 250.0 | 337.5 |
