"""Unit tests for deterministic IR, refusal, and latency metrics."""

from app.evaluation.metrics import (
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    refusal_metrics,
    token_f1,
)


def test_ir_metrics_exact_values():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = {"b", "d"}

    assert recall_at_k(retrieved, relevant, 1) == 0.0
    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 5) == 1.0
    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert hit_rate_at_k(retrieved, relevant, 2) == 1.0
    assert mrr_at_k(retrieved, relevant, 10) == 0.5  # first relevant at rank 2
    ndcg = ndcg_at_k(retrieved, relevant, 10)
    assert ndcg is not None and 0.6 < ndcg < 0.7


def test_refusal_metrics():
    records = [
        {"answerable": True, "abstained": False},   # TP
        {"answerable": True, "abstained": True},    # FN (false refusal)
        {"answerable": False, "abstained": True},   # TN (correct refusal)
        {"answerable": False, "abstained": True},   # TN
        {"answerable": False, "abstained": False},  # FP
    ]
    res = refusal_metrics(records)
    assert abs(res["correct_refusal_rate"] - (2 / 3)) < 1e-9
    assert abs(res["false_refusal_rate"] - 0.5) < 1e-9
    assert abs(res["answerability_precision"] - 0.5) < 1e-9
    assert abs(res["answerability_recall"] - 0.5) < 1e-9
    assert abs(res["answerability_f1"] - 0.5) < 1e-9


def test_token_f1_and_percentile():
    assert token_f1("Git tracks changes", "git tracks changes") == 1.0
    assert 0.0 < token_f1("Git tracks", "Git tracks file changes") < 1.0
    assert percentile([10, 20, 30, 40, 50], 50) == 30.0
    assert percentile([10, 20, 30, 40, 50], 95) == 48.0
