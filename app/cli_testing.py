"""Interactive CLI for testing the upgraded Hybrid RAG pipeline."""

from __future__ import annotations

from app.generation.generator import AnswerGenerator
from app.retrieval.retrieval_pipeline import RetrievalPipeline


def main() -> None:
    retriever = RetrievalPipeline()
    generator = AnswerGenerator()

    print("\n=== HYBRID RAG SYSTEM CLI (type 'exit' to quit) ===\n")
    while True:
        query = input("Question: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        chunks, ret_ms, rr_ms = retriever.run_with_timings(query)
        result = generator.generate_structured(
            query,
            chunks,
            retrieval_ms=ret_ms,
            reranking_ms=rr_ms,
        )
        print("\n--- ANSWER ---")
        print(result.answer)
        if result.references:
            print("\n--- USED REFERENCES ---")
            for ref in result.references:
                print(f"[{ref['index']}] {ref['source']} (Page {ref['page']})")
        print(
            f"\n[Evidence: {result.evidence.level} ({result.evidence.evidence_score:.2f}, "
            f"heuristic) | Verification: {result.verification.status} | "
            f"Refusal: {result.refusal_reason} | Total: {result.latency.total_ms:.0f} ms]\n"
        )


if __name__ == "__main__":
    main()
