"""CLI runner for reproducible RAG retrieval and ablation evaluations."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.config import get_settings
from app.evaluation.dataset_builder import build_benchmark
from app.evaluation.evaluator import Evaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Domain-Specific RAG Ablation Evaluation")
    parser.add_argument("--dataset", type=str, default=None, help="Path to benchmark JSON")
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test", "all"])
    parser.add_argument("--with-llm", action="store_true", help="Include local Ollama generation sample")
    parser.add_argument("--llm-sample-size", type=int, default=12)
    parser.add_argument("--rebuild-dataset", action="store_true", help="Regenerate benchmark JSON first")
    args = parser.parse_args()

    settings = get_settings()
    ds_path = Path(args.dataset or (settings.benchmark_dir / "benchmark_v1.json"))

    if args.rebuild_dataset or not ds_path.exists():
        print(f"Building benchmark dataset at {ds_path}...")
        build_benchmark(output_path=ds_path)

    evaluator = Evaluator()
    summary = evaluator.run_ablation(
        dataset_path=ds_path,
        split=args.split,
        with_llm=args.with_llm,
        llm_sample_size=args.llm_sample_size,
    )

    print("\n=== ABLATION SUMMARY ===")
    for mode in summary["modes"]:
        ir = mode["retrieval_metrics"]
        ref = mode["refusal_metrics"]
        lat = mode["latency_ms"]
        print(
            f"{mode['mode']:14s} | R@5={_f(ir['recall@5'])} | MRR@10={_f(ir['mrr@10'])} | "
            f"nDCG@10={_f(ir['ndcg@10'])} | Refusal={_f(ref['correct_refusal_rate'])} | "
            f"FalseRef={_f(ref['false_refusal_rate'])} | p50={_f(lat['total_p50'], 1)}ms"
        )
    print(f"\nReports saved to: {settings.benchmark_dir / 'results'}")


def _f(v, d=4):
    return "N/A" if v is None else f"{v:.{d}f}"


if __name__ == "__main__":
    main()
