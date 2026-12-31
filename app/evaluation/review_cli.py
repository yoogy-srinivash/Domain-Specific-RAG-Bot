"""Lightweight CLI workflow to inspect, approve, edit, or reject benchmark questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import get_settings


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Review CLI for benchmark questions")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(get_settings().benchmark_dir / "benchmark_v2.json"),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List questions by status/type")
    p_list.add_argument("--status", type=str, default=None)
    p_list.add_argument("--type", type=str, default=None)
    p_list.add_argument("--limit", type=int, default=20)

    p_show = sub.add_parser("show", help="Inspect one question in detail")
    p_show.add_argument("question_id")

    p_approve = sub.add_parser("approve", help="Mark a question manually_verified")
    p_approve.add_argument("question_id")
    p_approve.add_argument("--reviewer", required=True, help="Human reviewer name/initials")

    p_reject = sub.add_parser("reject", help="Mark a question rejected")
    p_reject.add_argument("question_id")
    p_reject.add_argument("--reason", default="")

    p_edit = sub.add_parser("edit", help="Edit question text or expected answer")
    p_edit.add_argument("question_id")
    p_edit.add_argument("--question", default=None)
    p_edit.add_argument("--expected-answer", default=None)

    args = parser.parse_args()
    path = Path(args.dataset)
    data = _load(path)
    questions = data.get("questions", [])

    if args.cmd == "list":
        filtered = [
            q for q in questions
            if (not args.status or q.get("review_status") == args.status)
            and (not args.type or q.get("question_type") == args.type)
        ]
        for q in filtered[: args.limit]:
            print(f"{q['question_id']} | {q['dataset_split']:4s} | {q['question_type']:22s} | {q['review_status']:19s} | {q['question']}")
        print(f"Showing {min(len(filtered), args.limit)} of {len(filtered)} matching questions.")
        return

    match = next((q for q in questions if q.get("question_id") == args.question_id), None)
    if not match:
        raise SystemExit(f"Question ID '{args.question_id}' not found in {path}")

    if args.cmd == "show":
        print(json.dumps(match, indent=2, ensure_ascii=False))
    elif args.cmd == "approve":
        match["review_status"] = "manually_verified"
        match["reviewer"] = args.reviewer
        _save(path, data)
        print(f"Approved {args.question_id} as manually_verified by {args.reviewer}.")
    elif args.cmd == "reject":
        match["review_status"] = "rejected"
        match["rejection_reason"] = args.reason
        _save(path, data)
        print(f"Rejected {args.question_id}.")
    elif args.cmd == "edit":
        if args.question is not None:
            match["question"] = args.question.strip()
        if args.expected_answer is not None:
            match["expected_answer"] = args.expected_answer.strip()
        _save(path, data)
        print(f"Updated {args.question_id}.")


if __name__ == "__main__":
    main()
