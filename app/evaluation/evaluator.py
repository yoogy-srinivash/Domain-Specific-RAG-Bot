"""Reproducible evaluation and ablation runner with JSON, CSV, Markdown, and chart exports."""

from __future__ import annotations

import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.confidence.scorer import EvidenceAssessor
from app.config import RetrievalMode, get_settings
from app.evaluation.metrics import (
    aggregate_retrieval_metrics,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    refusal_metrics,
    token_f1,
)
from app.generation.generator import AnswerGenerator
from app.generation.ollama_llm import load_llm
from app.logging_config import get_logger
from app.retrieval.retrieval_pipeline import RetrievalPipeline

logger = get_logger("evaluation.evaluator")


class Evaluator:
    """Runs retrieval and optional end-to-end RAG ablation experiments."""

    def __init__(
        self,
        retriever: Optional[RetrievalPipeline] = None,
        evidence_assessor: Optional[EvidenceAssessor] = None,
        generator: Optional[AnswerGenerator] = None,
    ):
        self.settings = get_settings()
        self.retriever = retriever or RetrievalPipeline.for_benchmark()
        self.evidence_assessor = evidence_assessor or EvidenceAssessor()
        self._generator = generator

    @property
    def generator(self) -> AnswerGenerator:
        if self._generator is None:
            self._generator = AnswerGenerator()
        return self._generator

    def evaluate_retrieval_mode(
        self,
        questions: list[dict[str, Any]],
        mode: RetrievalMode,
    ) -> dict[str, Any]:
        """Benchmark a single retrieval mode + evidence gate on the provided split."""
        per_query: list[dict[str, Any]] = []
        retrieval_latencies: list[float] = []
        rerank_latencies: list[float] = []
        total_latencies: list[float] = []
        refusal_records: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []

        for q in questions:
            q_text = q["question"]
            answerable = bool(q.get("answerable", False))
            relevant_ids = set(q.get("relevant_passage_ids") or [])

            t0 = time.perf_counter()
            chunks, ret_ms, rr_ms = self.retriever.run_with_timings(
                query=q_text,
                mode=mode,
                final_top_k=10,
            )
            evidence = self.evidence_assessor.assess(
                query=q_text,
                chunks=chunks[: self.settings.final_top_k],
            )
            tot_ms = (time.perf_counter() - t0) * 1000.0

            retrieved_ids = [c.chunk_id for c in chunks]
            abstained = not evidence.sufficient

            retrieval_latencies.append(ret_ms)
            rerank_latencies.append(rr_ms)
            total_latencies.append(tot_ms)
            refusal_records.append({"answerable": answerable, "abstained": abstained})

            row: dict[str, Any] = {
                "question_id": q.get("question_id"),
                "question": q_text,
                "question_type": q.get("question_type"),
                "answerable": answerable,
                "abstained": abstained,
                "evidence_score": round(evidence.evidence_score, 4),
                "refusal_reason": evidence.refusal_reason,
                "retrieval_ms": round(ret_ms, 2),
                "reranking_ms": round(rr_ms, 2),
                "total_ms": round(tot_ms, 2),
                "top_retrieved_ids": retrieved_ids[:5],
                "relevant_ids": sorted(relevant_ids),
            }
            for k in (1, 3, 5, 10):
                row[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
                row[f"precision@{k}"] = precision_at_k(retrieved_ids, relevant_ids, k)
                row[f"hit@{k}"] = hit_rate_at_k(retrieved_ids, relevant_ids, k)
            row["mrr@10"] = mrr_at_k(retrieved_ids, relevant_ids, 10)
            row["ndcg@10"] = ndcg_at_k(retrieved_ids, relevant_ids, 10)
            per_query.append(row)

            # Record failure cases for error analysis
            if answerable and (row["hit@5"] == 0.0 or abstained):
                errors.append(
                    {
                        "question_id": q.get("question_id"),
                        "mode": mode,
                        "failure_type": "false_refusal" if abstained else "retrieval_miss@5",
                        "question_type": q.get("question_type"),
                        "question": q_text,
                        "evidence_score": row["evidence_score"],
                        "top_retrieved_ids": row["top_retrieved_ids"],
                        "relevant_ids": row["relevant_ids"],
                    }
                )
            elif not answerable and not abstained:
                errors.append(
                    {
                        "question_id": q.get("question_id"),
                        "mode": mode,
                        "failure_type": "missed_refusal",
                        "question_type": q.get("question_type"),
                        "question": q_text,
                        "evidence_score": row["evidence_score"],
                    }
                )

        ir = aggregate_retrieval_metrics(per_query)
        ref = refusal_metrics(refusal_records)

        return {
            "mode": mode,
            "metric_type": "deterministic",
            "n_questions": len(questions),
            "retrieval_metrics": ir,
            "refusal_metrics": ref,
            "latency_ms": {
                "retrieval_p50": percentile(retrieval_latencies, 50),
                "retrieval_p95": percentile(retrieval_latencies, 95),
                "rerank_p50": percentile(rerank_latencies, 50),
                "rerank_p95": percentile(rerank_latencies, 95),
                "total_p50": percentile(total_latencies, 50),
                "total_p95": percentile(total_latencies, 95),
            },
            "error_count": len(errors),
            "errors": errors,
            "per_query": per_query,
        }

    def run_ablation(
        self,
        dataset_path: Optional[str | Path] = None,
        output_dir: Optional[str | Path] = None,
        split: str = "test",
        modes: Optional[list[RetrievalMode]] = None,
        with_llm: bool = False,
        llm_sample_size: int = 12,
    ) -> dict[str, Any]:
        """Execute ablation suite and export JSON, CSV, Markdown, and charts."""
        ds_path = Path(dataset_path or (self.settings.benchmark_dir / "benchmark_v1.json"))
        out_dir = Path(output_dir or (self.settings.benchmark_dir / "results"))
        out_dir.mkdir(parents=True, exist_ok=True)

        payload = json.loads(ds_path.read_text(encoding="utf-8"))
        all_questions = payload.get("questions", [])
        target_questions = [q for q in all_questions if q.get("dataset_split") == split]
        if not target_questions:
            target_questions = all_questions

        active_modes: list[RetrievalMode] = modes or [
            "dense",
            "bm25",
            "dense_rerank",
            "hybrid",
            "hybrid_rerank",
        ]

        results_by_mode: list[dict[str, Any]] = []
        all_errors: list[dict[str, Any]] = []
        for mode in active_modes:
            logger.info("Evaluating mode='%s' on %d '%s' questions...", mode, len(target_questions), split)
            res = self.evaluate_retrieval_mode(target_questions, mode)
            all_errors.extend(res["errors"])
            results_by_mode.append(res)

        llm_ablation: Optional[dict[str, Any]] = None
        if with_llm:
            llm_ablation = self._run_llm_sample(target_questions[:llm_sample_size])

        summary = {
            "benchmark_date": datetime.now(timezone.utc).isoformat(),
            "dataset_version": payload.get("dataset_version", "unknown"),
            "dataset_split": split,
            "n_questions": len(target_questions),
            "review_status": "candidate_synthetic",
            "config": {
                "embedding_model": self.settings.embedding_model_name,
                "reranker_model": self.settings.reranker_model_name,
                "llm_model": self.settings.ollama_model,
                "dense_top_k": self.settings.dense_top_k,
                "bm25_top_k": self.settings.bm25_top_k,
                "rrf_k": self.settings.rrf_k,
                "rerank_candidates": self.settings.rerank_candidates,
                "final_top_k": self.settings.final_top_k,
                "evidence_min_score": self.settings.evidence_min_score,
            },
            "hardware": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "device": self.settings.resolve_device(),
            },
            "modes": [
                {k: v for k, v in r.items() if k not in ("per_query", "errors")}
                for r in results_by_mode
            ],
            "llm_sample_evaluation": llm_ablation,
        }

        # Export JSON
        (out_dir / "ablation_results.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        (out_dir / "per_question_errors.json").write_text(
            json.dumps(all_errors[:300], indent=2), encoding="utf-8"
        )

        # Export CSV
        csv_path = out_dir / "ablation_summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "mode", "recall@1", "recall@3", "recall@5", "recall@10",
                "mrr@10", "ndcg@10", "correct_refusal_rate", "false_refusal_rate",
                "answerability_f1", "total_p50_ms", "total_p95_ms", "error_count",
            ])
            for r in summary["modes"]:
                ir = r["retrieval_metrics"]
                ref = r["refusal_metrics"]
                lat = r["latency_ms"]
                writer.writerow([
                    r["mode"],
                    _fmt(ir.get("recall@1")),
                    _fmt(ir.get("recall@3")),
                    _fmt(ir.get("recall@5")),
                    _fmt(ir.get("recall@10")),
                    _fmt(ir.get("mrr@10")),
                    _fmt(ir.get("ndcg@10")),
                    _fmt(ref.get("correct_refusal_rate")),
                    _fmt(ref.get("false_refusal_rate")),
                    _fmt(ref.get("answerability_f1")),
                    _fmt(lat.get("total_p50"), 2),
                    _fmt(lat.get("total_p95"), 2),
                    r["error_count"],
                ])

        # Export Markdown report
        self._write_markdown_report(summary, out_dir / "ablation_report.md")

        # Generate charts (best-effort)
        self._generate_charts(summary["modes"], out_dir)

        logger.info("Saved ablation outputs to %s", out_dir)
        return summary

    def _run_llm_sample(self, sample_questions: list[dict[str, Any]]) -> dict[str, Any]:
        """Run optional end-to-end generation comparison on a small sample using local Ollama."""
        client = load_llm()
        if not client.is_available():
            return {"status": "skipped", "reason": "ollama_unavailable"}

        records = []
        direct_f1s: list[float] = []
        rag_f1s: list[float] = []
        rag_gen_lat: list[float] = []

        for q in sample_questions:
            q_text = q["question"]
            expected = q.get("expected_answer", "")
            answerable = bool(q.get("answerable"))

            direct_resp = ""
            try:
                direct_resp = client.invoke(q_text)
            except Exception:
                direct_resp = ""

            chunks, ret_ms, rr_ms = self.retriever.run_with_timings(q_text, mode="hybrid_rerank")
            rag_res = self.generator.generate_structured(
                q_text,
                chunks,
                retrieval_mode="hybrid_rerank",
                retrieval_ms=ret_ms,
                reranking_ms=rr_ms,
            )
            rag_gen_lat.append(rag_res.latency.generation_ms)

            if answerable:
                direct_f1s.append(token_f1(direct_resp, expected))
                rag_f1s.append(token_f1(rag_res.answer, expected))

            records.append(
                {
                    "question_id": q.get("question_id"),
                    "answerable": answerable,
                    "rag_abstained": rag_res.abstained,
                    "verification_status": rag_res.verification.status,
                    "claim_support_rate": rag_res.verification.claim_support_rate,
                }
            )

        return {
            "status": "completed",
            "n_sample": len(sample_questions),
            "metric_type": "deterministic_token_f1_and_verification",
            "direct_llm_mean_token_f1": (sum(direct_f1s) / len(direct_f1s)) if direct_f1s else None,
            "hybrid_rag_mean_token_f1": (sum(rag_f1s) / len(rag_f1s)) if rag_f1s else None,
            "rag_generation_p50_ms": percentile(rag_gen_lat, 50),
            "records": records,
        }

    @staticmethod
    def _write_markdown_report(summary: dict[str, Any], path: Path) -> None:
        lines = [
            "# Ablation Benchmark Report",
            "",
            f"- **Date (UTC):** {summary['benchmark_date']}",
            f"- **Dataset:** `{summary['dataset_version']}` (split: `{summary['dataset_split']}`, n={summary['n_questions']})",
            f"- **Review Status:** `{summary['review_status']}`",
            f"- **Embedding Model:** `{summary['config']['embedding_model']}`",
            f"- **Reranker Model:** `{summary['config']['reranker_model']}`",
            f"- **Device:** `{summary['hardware']['device']}`",
            "",
            "> **Metric Honesty Note:** All values below are deterministic measurements executed directly against the indexed corpus. Uncomputed LLM-judged metrics are reported as N/A.",
            "",
            "| Mode | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Correct Refusal | False Refusal | Ans. F1 | Latency p50 (ms) | Latency p95 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in summary["modes"]:
            ir = r["retrieval_metrics"]
            ref = r["refusal_metrics"]
            lat = r["latency_ms"]
            lines.append(
                f"| `{r['mode']}` | {_fmt(ir.get('recall@1'))} | {_fmt(ir.get('recall@3'))} | "
                f"{_fmt(ir.get('recall@5'))} | {_fmt(ir.get('recall@10'))} | "
                f"{_fmt(ir.get('mrr@10'))} | {_fmt(ir.get('ndcg@10'))} | "
                f"{_fmt(ref.get('correct_refusal_rate'))} | {_fmt(ref.get('false_refusal_rate'))} | "
                f"{_fmt(ref.get('answerability_f1'))} | {_fmt(lat.get('total_p50'), 1)} | {_fmt(lat.get('total_p95'), 1)} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _generate_charts(modes_data: list[dict[str, Any]], out_dir: Path) -> None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            names = [m["mode"] for m in modes_data]
            r5 = [m["retrieval_metrics"].get("recall@5") or 0.0 for m in modes_data]
            mrr = [m["retrieval_metrics"].get("mrr@10") or 0.0 for m in modes_data]
            ndcg = [m["retrieval_metrics"].get("ndcg@10") or 0.0 for m in modes_data]

            x = range(len(names))
            width = 0.25
            fig, ax = plt.subplots(figsize=(9, 4.8))
            ax.bar([i - width for i in x], r5, width, label="Recall@5", color="#2563eb")
            ax.bar(list(x), mrr, width, label="MRR@10", color="#0f766e")
            ax.bar([i + width for i in x], ndcg, width, label="nDCG@10", color="#475569")
            ax.set_xticks(list(x))
            ax.set_xticklabels(names, rotation=15)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Score")
            ax.set_title("Retrieval Mode Ablation Comparison")
            ax.legend()
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            fig.tight_layout()
            fig.savefig(out_dir / "retrieval_comparison.png", dpi=150)
            plt.close(fig)

            p50 = [m["latency_ms"].get("total_p50") or 0.0 for m in modes_data]
            p95 = [m["latency_ms"].get("total_p95") or 0.0 for m in modes_data]
            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.bar([i - 0.18 for i in x], p50, 0.36, label="p50 (ms)", color="#0284c7")
            ax.bar([i + 0.18 for i in x], p95, 0.36, label="p95 (ms)", color="#ea580c")
            ax.set_xticks(list(x))
            ax.set_xticklabels(names, rotation=15)
            ax.set_ylabel("Latency (ms)")
            ax.set_title("Retrieval + Reranking Latency by Mode")
            ax.legend()
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            fig.tight_layout()
            fig.savefig(out_dir / "latency_comparison.png", dpi=150)
            plt.close(fig)
        except Exception as exc:
            logger.warning("Chart generation skipped: %s", exc)


def _fmt(val: Optional[float], digits: int = 4) -> str:
    return "N/A" if val is None else f"{val:.{digits}f}"
