"""Automated dataset integrity tests for benchmark_v2.json."""

import json
from pathlib import Path

from app.evaluation.benchmark_v2 import validate_benchmark
from app.ingestion.embedder import VectorStoreManager


def test_benchmark_v2_integrity_and_zero_leakage():
    ds_path = Path("data/benchmark/benchmark_v2.json")
    assert ds_path.exists(), "benchmark_v2.json must exist"
    payload = json.loads(ds_path.read_text(encoding="utf-8"))

    valid_ids = None
    bench_chroma = Path("storage/benchmark_chroma")
    if bench_chroma.exists():
        store = VectorStoreManager.for_benchmark()
        if store.count() > 0:
            valid_ids = {c["chunk_id"] for c in store.get_all_chunks()}

    report = validate_benchmark(payload, valid_chunk_ids=valid_ids)
    assert report["valid"] is True, f"Integrity issues: {report['issues']}"
    assert report["total_questions"] >= 200
    assert report["unique_questions"] == report["total_questions"]
    assert report["duplicate_count"] == 0
    assert report["dev_test_exact_leaks"] == 0
    assert report["dev_test_group_leaks"] == 0

    # Ensure no synthetic question falsely claims manual verification
    for q in payload["questions"]:
        if q["review_status"] == "manually_verified":
            assert q.get("reviewer"), f"{q['question_id']} missing reviewer"


def test_benchmark_v1_preserved():
    assert Path("data/benchmark/benchmark_v1.json").exists()
    assert Path("data/benchmark/results/ablation_results.json").exists()
