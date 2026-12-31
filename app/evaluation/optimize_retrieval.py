"""Phase 5: Retrieval optimization on dev split (weighted RRF, candidate counts, adaptive rerank)."""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.evaluation.metrics import (
    aggregate_retrieval_metrics,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
)
from app.logging_config import get_logger
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.retrieval_pipeline import RetrievalPipeline

logger = get_logger("evaluation.optimize_retrieval")


def _eval_config(
    retriever: RetrievalPipeline,
    answerable_qs: list[dict[str, Any]],
    *,
    name: str,
    w_dense: float,
    w_bm25: float,
    rerank_candidates: int,
    use_reranker: bool,
    adaptive_rerank: bool = False,
    adaptive_bm25_ratio: float = 1.6,
) -> dict[str, Any]:
    per_q = []
    latencies = []
    rerank_calls = 0

    tracemalloc.start()
    for q in answerable_qs:
        q_text = q["question"]
        rel_ids = set(q.get("relevant_passage_ids") or [])
        t0 = time.perf_counter()

        dense_res = retriever.dense_retriever.retrieve(q_text, top_k=20)
        bm25_res = retriever.bm25_retriever.retrieve(q_text, top_k=20)
        fused = reciprocal_rank_fusion(
            dense_res,
            bm25_res,
            rrf_k=60,
            top_n=max(rerank_candidates, 10),
            w_dense=w_dense,
            w_bm25=w_bm25,
        )

        final_docs = fused[:10]
        if use_reranker and fused:
            skip = False
            if adaptive_rerank and len(bm25_res) >= 2 and dense_res:
                top_bm25 = bm25_res[0].bm25_score or 0.0
                sec_bm25 = bm25_res[1].bm25_score or 1e-6
                # Skip expensive cross-encoder when dense & BM25 agree on rank #1 with strong margin
                if (
                    bm25_res[0].chunk_id == dense_res[0].chunk_id
                    and top_bm25 >= sec_bm25 * adaptive_bm25_ratio
                ):
                    skip = True
            if not skip:
                rerank_calls += 1
                final_docs = retriever.reranker.rerank(
                    q_text,
                    fused[:rerank_candidates],
                    top_n=10,
                )

        ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(ms)
        ret_ids = [c.chunk_id for c in final_docs]
        row: dict[str, Any] = {}
        for k in (1, 3, 5, 10):
            row[f"recall@{k}"] = recall_at_k(ret_ids, rel_ids, k)
            row[f"precision@{k}"] = precision_at_k(ret_ids, rel_ids, k)
            row[f"hit@{k}"] = hit_rate_at_k(ret_ids, rel_ids, k)
        row["mrr@10"] = mrr_at_k(ret_ids, rel_ids, 10)
        row["ndcg@10"] = ndcg_at_k(ret_ids, rel_ids, 10)
        per_q.append(row)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ir = aggregate_retrieval_metrics(per_q)
    return {
        "config_name": name,
        "w_dense": w_dense,
        "w_bm25": w_bm25,
        "rerank_candidates": rerank_candidates,
        "use_reranker": use_reranker,
        "adaptive_rerank": adaptive_rerank,
        "rerank_call_rate": round(rerank_calls / max(1, len(answerable_qs)), 3),
        "retrieval_metrics": {
            k: (round(float(v), 4) if v is not None else None) for k, v in ir.items()
        },
        "latency_p50_ms": round(float(percentile(latencies, 50) or 0.0), 2),
        "latency_p95_ms": round(float(percentile(latencies, 95) or 0.0), 2),
        "peak_py_mem_mb": round(peak_bytes / (1024 * 1024), 2),
    }


def run_optimization(
    dataset_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    ds_path = Path(dataset_path or (settings.benchmark_dir / "benchmark_v2.json"))
    out_dir = Path(output_dir or (settings.benchmark_dir / "results_v2"))
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(ds_path.read_text(encoding="utf-8"))
    dev_ans = [q for q in payload["questions"] if q["dataset_split"] == "dev" and q["answerable"]]
    test_ans = [q for q in payload["questions"] if q["dataset_split"] == "test" and q["answerable"]]

    retriever = RetrievalPipeline.for_benchmark()

    candidates = [
        ("rrf_w_0.5_1.5_no_rr", 0.5, 1.5, 10, False, False),
        ("rrf_w_1.0_1.0_no_rr", 1.0, 1.0, 10, False, False),
        ("rrf_w_1.0_2.0_no_rr", 1.0, 2.0, 10, False, False),
        ("rrf_w_1.5_1.0_no_rr", 1.5, 1.0, 10, False, False),
        ("hybrid_rr_k5", 1.0, 1.0, 5, True, False),
        ("hybrid_rr_k10", 1.0, 1.0, 10, True, False),
        ("hybrid_rr_k15", 1.0, 1.0, 15, True, False),
        ("hybrid_rr_k20", 1.0, 1.0, 20, True, False),
        ("hybrid_w_0.5_1.5_rr_k15", 0.5, 1.5, 15, True, False),
        ("hybrid_adaptive_rr_k15", 1.0, 1.0, 15, True, True),
    ]

    dev_results = []
    for name, wd, wb, rc, use_rr, adaptive in candidates:
        logger.info("Benchmarking '%s' on dev (n=%d answerable)...", name, len(dev_ans))
        res = _eval_config(
            retriever,
            dev_ans,
            name=name,
            w_dense=wd,
            w_bm25=wb,
            rerank_candidates=rc,
            use_reranker=use_rr,
            adaptive_rerank=adaptive,
        )
        dev_results.append(res)

    # Select winning config strictly on dev split by (MRR@10, Recall@5, -latency_p50)
    best_dev = max(
        dev_results,
        key=lambda r: (
            r["retrieval_metrics"]["mrr@10"] or 0.0,
            r["retrieval_metrics"]["recall@5"] or 0.0,
            -r["latency_p50_ms"],
        ),
    )

    # Evaluate selected winner ONCE on held-out test split
    test_winner = _eval_config(
        retriever,
        test_ans,
        name=best_dev["config_name"],
        w_dense=best_dev["w_dense"],
        w_bm25=best_dev["w_bm25"],
        rerank_candidates=best_dev["rerank_candidates"],
        use_reranker=best_dev["use_reranker"],
        adaptive_rerank=best_dev["adaptive_rerank"],
    )

    report = {
        "dataset": ds_path.name,
        "dev_answerable_n": len(dev_ans),
        "test_answerable_n": len(test_ans),
        "dev_ablation": dev_results,
        "selected_on_dev": best_dev["config_name"],
        "held_out_test_winner": test_winner,
    }
    (out_dir / "retrieval_optimization.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize hybrid retrieval parameters on dev split")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    rep = run_optimization(args.dataset, args.out)
    for r in rep["dev_ablation"]:
        m = r["retrieval_metrics"]
        print(
            f"{r['config_name']:24s} | R@5={m['recall@5']:.4f} | MRR@10={m['mrr@10']:.4f} | "
            f"nDCG@10={m['ndcg@10']:.4f} | p50={r['latency_p50_ms']:5.1f}ms | rr_rate={r['rerank_call_rate']:.2f}"
        )
    print("\nSELECTED ON DEV:", rep["selected_on_dev"])
    print("HELD-OUT TEST:", json.dumps(rep["held_out_test_winner"], indent=2))


if __name__ == "__main__":
    main()
