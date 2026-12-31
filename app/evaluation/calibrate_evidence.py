"""Phase 3: Evidence gate calibration, false-refusal root-cause analysis, and plots.

STRICT HYGIENE:
- ALL threshold tuning, feature weighting, and model selection happen on the `dev` split
  using grouped cross-validation (so paired paraphrases never leak across folds).
- The held-out `test` split is evaluated ONCE using the selected dev configuration.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.confidence.scorer import EvidenceAssessor
from app.config import get_settings
from app.evaluation.metrics import refusal_metrics
from app.logging_config import get_logger
from app.retrieval.retrieval_pipeline import RetrievalPipeline

logger = get_logger("evaluation.calibrate_evidence")

FEATURE_NAMES = [
    "top_reranker_logit",
    "mean_top3_reranker_logit",
    "top_dense_sim",
    "mean_top3_dense_sim",
    "top_bm25_score",
    "retriever_agreement",
    "evidence_coverage",
    "score_margin",
    "top_rrf_score",
]


def _extract_rich_features(
    assessor: EvidenceAssessor,
    query: str,
    chunks: list,
) -> dict[str, float]:
    base = assessor.extract_features(query, chunks)
    reranks = sorted(
        [c.reranker_score for c in chunks if c.reranker_score is not None],
        reverse=True,
    )
    denses = sorted(
        [c.dense_score for c in chunks if c.dense_score is not None],
        reverse=True,
    )
    bm25s = sorted(
        [c.bm25_score for c in chunks if c.bm25_score is not None],
        reverse=True,
    )
    rrfs = sorted(
        [c.rrf_score for c in chunks if c.rrf_score is not None],
        reverse=True,
    )
    top_rr = reranks[0] if reranks else -10.0
    second_rr = reranks[1] if len(reranks) > 1 else top_rr
    return {
        "top_reranker_logit": float(top_rr),
        "mean_top3_reranker_logit": float(np.mean(reranks[:3])) if reranks else -10.0,
        "top_dense_sim": float(denses[0]) if denses else 0.0,
        "mean_top3_dense_sim": float(np.mean(denses[:3])) if denses else 0.0,
        "top_bm25_score": float(bm25s[0]) if bm25s else 0.0,
        "retriever_agreement": float(base["retriever_agreement"]),
        "evidence_coverage": float(base["evidence_coverage"]),
        "score_margin": float(top_rr - second_rr),
        "top_rrf_score": float(rrfs[0]) if rrfs else 0.0,
        "heuristic_score": float(assessor.assess(query, chunks).evidence_score),
    }


def _collect_dataset(
    retriever: RetrievalPipeline,
    assessor: EvidenceAssessor,
    questions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for q in questions:
        chunks, ret_ms, rr_ms = retriever.run_with_timings(
            q["question"],
            mode="hybrid_rerank",
            final_top_k=5,
        )
        feats = _extract_rich_features(assessor, q["question"], chunks)
        ev = assessor.assess(q["question"], chunks)
        top_ids = {c.chunk_id for c in chunks[:5]}
        rel_ids = set(q.get("relevant_passage_ids") or [])
        hit_at_5 = bool(top_ids & rel_ids) if rel_ids else False
        rows.append(
            {
                "question_id": q["question_id"],
                "group_id": q.get("group_id", q["question_id"]),
                "question_type": q["question_type"],
                "answerable": int(bool(q["answerable"])),
                "hit_at_5": hit_at_5,
                "baseline_abstained": not ev.sufficient,
                "baseline_reason": ev.explanation,
                "retrieval_ms": ret_ms,
                "rerank_ms": rr_ms,
                **feats,
            }
        )
    return rows


def _classify_false_refusals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    causes: Counter[str] = Counter()
    samples: list[dict[str, Any]] = []
    for r in rows:
        if r["answerable"] == 1 and r["baseline_abstained"]:
            if not r["hit_at_5"]:
                cause = "retrieval_or_reranking_miss"
            elif r["top_reranker_logit"] < -3.0:
                cause = "reranker_logit_too_strict"
            else:
                cause = "excessive_evidence_threshold"
            causes[cause] += 1
            samples.append(
                {
                    "question_id": r["question_id"],
                    "question_type": r["question_type"],
                    "cause": cause,
                    "top_reranker_logit": round(r["top_reranker_logit"], 3),
                    "heuristic_score": round(r["heuristic_score"], 3),
                    "hit_at_5": r["hit_at_5"],
                }
            )
    return {"counts": dict(causes), "samples": samples[:30]}


def _find_best_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_grid: int = 81,
) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
    lo, hi = float(np.min(scores)), float(np.max(scores))
    thresholds = np.linspace(lo, hi, n_grid)
    table: list[dict[str, Any]] = []
    best_thresh = float(thresholds[0])
    best_f1 = -1.0
    best_metrics: dict[str, Any] = {}

    for t in thresholds:
        abstained = scores < t
        recs = [
            {"answerable": bool(y), "abstained": bool(a)}
            for y, a in zip(y_true, abstained)
        ]
        m = refusal_metrics(recs)
        f1 = m["answerability_f1"] or 0.0
        entry = {
            "threshold": round(float(t), 4),
            "correct_refusal_rate": round(float(m["correct_refusal_rate"] or 0.0), 4),
            "false_refusal_rate": round(float(m["false_refusal_rate"] or 0.0), 4),
            "answerability_precision": round(float(m["answerability_precision"] or 0.0), 4),
            "answerability_recall": round(float(m["answerability_recall"] or 0.0), 4),
            "answerability_f1": round(float(f1), 4),
        }
        table.append(entry)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(t)
            best_metrics = entry

    return best_thresh, best_metrics, table


def _eval_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    abstained = scores < threshold
    recs = [{"answerable": bool(y), "abstained": bool(a)} for y, a in zip(y_true, abstained)]
    m = refusal_metrics(recs)
    cm = confusion_matrix(y_true, (~abstained).astype(int), labels=[0, 1]).tolist()
    return {
        "threshold": round(float(threshold), 4),
        **{k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in m.items()},
        "confusion_matrix_tn_fp_fn_tp": cm,
    }


def _save_plots(
    y_test: np.ndarray,
    prob_test: np.ndarray,
    abstained_test: np.ndarray,
    out_dir: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # PR curve
        prec, rec, _ = precision_recall_curve(y_test, prob_test)
        ap = average_precision_score(y_test, prob_test)
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.plot(rec, prec, color="#0f766e", lw=2, label=f"Calibrated LR (AP={ap:.3f})")
        ax.set_xlabel("Recall (Answerable)")
        ax.set_ylabel("Precision")
        ax.set_title("Evidence Gate Precision-Recall Curve (Held-Out Test)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "pr_curve.png", dpi=150)
        plt.close(fig)

        # Calibration curve
        prob_true, prob_pred = calibration_curve(y_test, prob_test, n_bins=8, strategy="uniform")
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect calibration")
        ax.plot(prob_pred, prob_true, "o-", color="#2563eb", label="Calibrated LR")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction answerable")
        ax.set_title("Reliability / Calibration Curve (Held-Out Test)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "calibration_curve.png", dpi=150)
        plt.close(fig)

        # Confusion matrix
        cm = confusion_matrix(y_test, (~abstained_test).astype(int), labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5, 4.2))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Refuse", "Answer"])
        ax.set_yticklabels(["Unanswerable", "Answerable"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Evidence Gate Confusion Matrix (Test)")
        fig.tight_layout()
        fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
        plt.close(fig)
    except Exception as exc:
        logger.warning("Failed to save calibration plots: %s", exc)


def run_calibration(
    dataset_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    ds_path = Path(dataset_path or (settings.benchmark_dir / "benchmark_v2.json"))
    out_dir = Path(output_dir or (settings.benchmark_dir / "results_v2"))
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(ds_path.read_text(encoding="utf-8"))
    questions = payload["questions"]
    dev_qs = [q for q in questions if q["dataset_split"] == "dev"]
    test_qs = [q for q in questions if q["dataset_split"] == "test"]

    retriever = RetrievalPipeline.for_benchmark()
    assessor = EvidenceAssessor()

    t0 = time.perf_counter()
    logger.info("Extracting hybrid_rerank evidence features on dev (n=%d) and test (n=%d)...", len(dev_qs), len(test_qs))
    dev_rows = _collect_dataset(retriever, assessor, dev_qs)
    test_rows = _collect_dataset(retriever, assessor, test_qs)
    elapsed_s = time.perf_counter() - t0

    X_dev = np.array([[r[f] for f in FEATURE_NAMES] for r in dev_rows], dtype=float)
    y_dev = np.array([r["answerable"] for r in dev_rows], dtype=int)
    groups_dev = np.array([r["group_id"] for r in dev_rows])

    X_test = np.array([[r[f] for f in FEATURE_NAMES] for r in test_rows], dtype=float)
    y_test = np.array([r["answerable"] for r in test_rows], dtype=int)

    # Feature distributions on dev split
    feat_dist = {}
    for i, name in enumerate(FEATURE_NAMES):
        pos = X_dev[y_dev == 1, i]
        neg = X_dev[y_dev == 0, i]
        feat_dist[name] = {
            "answerable_mean": round(float(np.mean(pos)), 4),
            "answerable_std": round(float(np.std(pos)), 4),
            "unanswerable_mean": round(float(np.mean(neg)), 4),
            "unanswerable_std": round(float(np.std(neg)), 4),
        }

    # 1. Existing heuristic baseline (dev tuned threshold & default)
    h_dev = np.array([r["heuristic_score"] for r in dev_rows])
    h_test = np.array([r["heuristic_score"] for r in test_rows])
    h_best_t, h_dev_best, h_table = _find_best_threshold(y_dev, h_dev)

    # 2. Cross-encoder raw logit threshold baseline
    ce_dev = np.array([r["top_reranker_logit"] for r in dev_rows])
    ce_test = np.array([r["top_reranker_logit"] for r in test_rows])
    ce_best_t, ce_dev_best, _ = _find_best_threshold(y_dev, ce_dev)

    # 3. Logistic Regression (grouped 5-fold CV on dev ONLY)
    gkf = GroupKFold(n_splits=5)
    lr_oof = np.zeros(len(y_dev))
    for tr_idx, va_idx in gkf.split(X_dev, y_dev, groups_dev):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=42))
        pipe.fit(X_dev[tr_idx], y_dev[tr_idx])
        lr_oof[va_idx] = pipe.predict_proba(X_dev[va_idx])[:, 1]
    lr_best_t, lr_dev_best, lr_table = _find_best_threshold(y_dev, lr_oof)
    lr_final = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=42))
    lr_final.fit(X_dev, y_dev)
    lr_test_probs = lr_final.predict_proba(X_test)[:, 1]

    # 4. Calibrated Logistic Regression (sigmoid Platt scaling on dev ONLY)
    cal_oof = np.zeros(len(y_dev))
    for tr_idx, va_idx in gkf.split(X_dev, y_dev, groups_dev):
        base = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=42))
        cal = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        cal.fit(X_dev[tr_idx], y_dev[tr_idx])
        cal_oof[va_idx] = cal.predict_proba(X_dev[va_idx])[:, 1]
    cal_best_t, cal_dev_best, _ = _find_best_threshold(y_dev, cal_oof)
    cal_final = CalibratedClassifierCV(
        make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=42)),
        method="sigmoid",
        cv=3,
    )
    cal_final.fit(X_dev, y_dev)
    cal_test_probs = cal_final.predict_proba(X_test)[:, 1]

    # Write threshold table CSV (dev split for LR)
    with (out_dir / "threshold_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lr_table[0].keys()))
        writer.writeheader()
        writer.writerows(lr_table)

    # Save plots on held-out test set (evaluated ONCE)
    _save_plots(y_test, cal_test_probs, cal_test_probs < cal_best_t, out_dir)

    report = {
        "dataset": str(ds_path.name),
        "dev_n": len(dev_rows),
        "test_n": len(test_rows),
        "feature_extraction_seconds": round(elapsed_s, 2),
        "feature_names": FEATURE_NAMES,
        "feature_distributions_dev": feat_dist,
        "false_refusal_analysis_dev": _classify_false_refusals(dev_rows),
        "dev_cv_results": {
            "heuristic_default_gate": _eval_at_threshold(y_dev, h_dev, settings.evidence_min_score),
            "heuristic_dev_tuned": h_dev_best,
            "cross_encoder_logit_dev_tuned": ce_dev_best,
            "logistic_regression_oof": {
                **lr_dev_best,
                "brier_score": round(float(brier_score_loss(y_dev, lr_oof)), 4),
            },
            "calibrated_lr_oof": {
                **cal_dev_best,
                "brier_score": round(float(brier_score_loss(y_dev, cal_oof)), 4),
            },
        },
        "held_out_test_results": {
            "heuristic_default_0_35": _eval_at_threshold(y_test, h_test, settings.evidence_min_score),
            "heuristic_dev_tuned": _eval_at_threshold(y_test, h_test, h_best_t),
            "cross_encoder_logit_dev_tuned": _eval_at_threshold(y_test, ce_test, ce_best_t),
            "logistic_regression_dev_tuned": {
                **_eval_at_threshold(y_test, lr_test_probs, lr_best_t),
                "brier_score": round(float(brier_score_loss(y_test, lr_test_probs)), 4),
                "average_precision": round(float(average_precision_score(y_test, lr_test_probs)), 4),
            },
            "calibrated_lr_dev_tuned": {
                **_eval_at_threshold(y_test, cal_test_probs, cal_best_t),
                "brier_score": round(float(brier_score_loss(y_test, cal_test_probs)), 4),
                "average_precision": round(float(average_precision_score(y_test, cal_test_probs)), 4),
            },
        },
        "note": (
            "All thresholds and models were fit strictly on dev using GroupKFold CV. "
            "Test results reflect a single evaluation pass on the isolated test split."
        ),
    }

    (out_dir / "evidence_calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate RAG evidence gate on dev split")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    rep = run_calibration(args.dataset, args.out)
    print(json.dumps({
        "dev_cv": rep["dev_cv_results"],
        "held_out_test": rep["held_out_test_results"],
        "false_refusals_dev": rep["false_refusal_analysis_dev"]["counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
