"""Deterministic information retrieval, refusal, citation, and latency metrics."""

from __future__ import annotations

import math
import re
from typing import Iterable, Optional, Sequence


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\s]", " ", (text or "").lower())).strip()


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> Optional[float]:
    if not relevant_ids:
        return None
    top = set(retrieved_ids[:k])
    return len(top & relevant_ids) / len(relevant_ids)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> Optional[float]:
    if not relevant_ids or k <= 0:
        return None
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / k


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> Optional[float]:
    if not relevant_ids:
        return None
    return 1.0 if any(cid in relevant_ids for cid in retrieved_ids[:k]) else 0.0


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 10) -> Optional[float]:
    if not relevant_ids:
        return None
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 10) -> Optional[float]:
    if not relevant_ids:
        return None
    dcg = 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """Standard normalized token-level F1 score (deterministic answer overlap metric)."""
    pred_tokens = _normalize_text(prediction).split()
    ref_tokens = _normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_counts: dict[str, int] = {}
    for t in pred_tokens:
        pred_counts[t] = pred_counts.get(t, 0) + 1
    common = 0
    for t in ref_tokens:
        if pred_counts.get(t, 0) > 0:
            common += 1
            pred_counts[t] -= 1
    if common == 0:
        return 0.0
    prec = common / len(pred_tokens)
    rec = common / len(ref_tokens)
    return 2 * prec * rec / (prec + rec)


def refusal_metrics(records: Iterable[dict]) -> dict[str, Optional[float]]:
    """Compute refusal and answerability classification metrics.

    Each record requires `answerable: bool` and `abstained: bool`.
    Positive class for answerability = answerable (not abstained).
    """
    tp = fp = tn = fn = 0
    for r in records:
        answerable = bool(r.get("answerable"))
        abstained = bool(r.get("abstained"))
        if answerable and not abstained:
            tp += 1
        elif answerable and abstained:
            fn += 1  # False refusal
        elif not answerable and abstained:
            tn += 1  # Correct refusal
        else:
            fp += 1  # Answered an unanswerable question

    total_unans = tn + fp
    total_ans = tp + fn

    correct_refusal_rate = (tn / total_unans) if total_unans > 0 else None
    false_refusal_rate = (fn / total_ans) if total_ans > 0 else None
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (
        (2 * precision * recall / (precision + recall))
        if precision is not None and recall is not None and (precision + recall) > 0
        else (0.0 if precision is not None and recall is not None else None)
    )

    return {
        "correct_refusal_rate": correct_refusal_rate,
        "false_refusal_rate": false_refusal_rate,
        "answerability_precision": precision,
        "answerability_recall": recall,
        "answerability_f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    idx = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    weight = idx - lo
    return float(s[lo] * (1.0 - weight) + s[hi] * weight)


def aggregate_retrieval_metrics(per_query: Sequence[dict]) -> dict[str, Optional[float]]:
    """Aggregate per-query IR metrics over answerable queries only."""
    ks = (1, 3, 5, 10)
    out: dict[str, Optional[float]] = {}

    for k in ks:
        rec_vals = [q[f"recall@{k}"] for q in per_query if q.get(f"recall@{k}") is not None]
        prec_vals = [q[f"precision@{k}"] for q in per_query if q.get(f"precision@{k}") is not None]
        hit_vals = [q[f"hit@{k}"] for q in per_query if q.get(f"hit@{k}") is not None]
        out[f"recall@{k}"] = (sum(rec_vals) / len(rec_vals)) if rec_vals else None
        out[f"precision@{k}"] = (sum(prec_vals) / len(prec_vals)) if prec_vals else None
        out[f"hit@{k}"] = (sum(hit_vals) / len(hit_vals)) if hit_vals else None

    mrr_vals = [q["mrr@10"] for q in per_query if q.get("mrr@10") is not None]
    ndcg_vals = [q["ndcg@10"] for q in per_query if q.get("ndcg@10") is not None]
    out["mrr@10"] = (sum(mrr_vals) / len(mrr_vals)) if mrr_vals else None
    out["ndcg@10"] = (sum(ndcg_vals) / len(ndcg_vals)) if ndcg_vals else None
    return out
