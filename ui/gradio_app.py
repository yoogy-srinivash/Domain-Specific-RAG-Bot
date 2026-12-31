"""Updated interactive Gradio UI (retained alongside the React frontend)."""

from __future__ import annotations

import gradio as gr

from app.generation.generator import AnswerGenerator
from app.retrieval.retrieval_pipeline import VALID_MODES, RetrievalPipeline

retriever = RetrievalPipeline()
generator = AnswerGenerator()


def rag_chat(query: str, mode: str, top_k: int) -> str:
    if not query or not query.strip():
        return "Please enter a question."
    chunks, ret_ms, rr_ms = retriever.run_with_timings(
        query,
        mode=mode,  # type: ignore[arg-type]
        final_top_k=int(top_k),
    )
    res = generator.generate_structured(
        query,
        chunks,
        retrieval_mode=mode,
        retrieval_ms=ret_ms,
        reranking_ms=rr_ms,
    )
    parts = [res.answer]
    if res.references:
        parts.append("\n### Used References")
        for ref in res.references:
            parts.append(f"- **[{ref['index']}]** `{ref['source']}` — Page {ref['page']}")
    label = "Calibrated Prob" if res.evidence.is_calibrated_probability else "Heuristic Evidence"
    parts.append(
        f"\n---\n**{label}:** {res.evidence.level} ({res.evidence.evidence_score:.2f}) | "
        f"**Verification:** `{res.verification.status}` | "
        f"**Refusal Reason:** `{res.refusal_reason}` | "
        f"**Total Latency:** {res.latency.total_ms:.0f} ms"
    )
    return "\n".join(parts)


with gr.Blocks(title="Domain-Specific Hybrid RAG Platform") as demo:
    gr.Markdown("# Domain-Specific Hybrid RAG Platform (Legacy Gradio UI)")
    gr.Markdown("Hybrid Retrieval (Dense + BM25 + RRF) + Cross-Encoder Reranking + Evidence Gate + Citation Verification.")

    with gr.Row():
        query_input = gr.Textbox(
            label="Question",
            placeholder="e.g., What is the difference between git fetch and git pull?",
            lines=2,
            scale=4,
        )
    with gr.Row():
        mode_dropdown = gr.Dropdown(
            choices=list(VALID_MODES),
            value="hybrid_rerank",
            label="Retrieval Mode",
        )
        top_k_slider = gr.Slider(1, 10, value=5, step=1, label="Final Context Chunks")

    submit_button = gr.Button("Submit", variant="primary")
    output_box = gr.Markdown(label="Grounded Answer")

    submit_button.click(fn=rag_chat, inputs=[query_input, mode_dropdown, top_k_slider], outputs=output_box)
    query_input.submit(fn=rag_chat, inputs=[query_input, mode_dropdown, top_k_slider], outputs=output_box)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
