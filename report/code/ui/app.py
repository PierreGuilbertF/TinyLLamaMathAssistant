#!/usr/bin/env python3
"""Gradio UI for TinyLlama Math Assistant (base / fine-tuned, prompt, RAG)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr

# Allow `python report/code/ui/app.py` without installing a package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import AssistantEngine, Metrics, load_default_prompt, metrics_to_markdown


def build_ui(engine: AssistantEngine) -> gr.Blocks:
    default_prompt = load_default_prompt()

    with gr.Blocks(title="TinyLlama Math Assistant") as demo:
        gr.Markdown("# TinyLlama Math Assistant")

        with gr.Row(equal_height=True):
            # Thin left: options
            with gr.Column(scale=1, min_width=160):
                gr.Markdown("### Options")
                model_choice = gr.Radio(
                    choices=[
                        ("Original", "base"),
                        ("Fine-tuned", "finetuned"),
                    ],
                    value="base",
                    label="Model",
                )
                use_prompt = gr.Checkbox(label="Use prompt", value=True)
                use_rag = gr.Checkbox(label="Use RAG", value=False)
                submit = gr.Button("Ask", variant="primary")

            # Center: prompt + question
            with gr.Column(scale=4):
                with gr.Row(equal_height=True):
                    preprompt = gr.Textbox(
                        label="Preprompt",
                        value=default_prompt,
                        lines=14,
                        info="Editable. Used when “Use prompt” is checked.",
                    )
                    question = gr.Textbox(
                        label="Question",
                        placeholder="Enter your mathematical question…",
                        lines=14,
                    )

            # Thin right: metrics
            with gr.Column(scale=1, min_width=180):
                gr.Markdown("### Metrics")
                metrics = gr.Markdown(value=metrics_to_markdown(Metrics()))

        # Bottom: answer
        answer = gr.Textbox(label="Answer", lines=12)
        sources = gr.Textbox(label="Retrieved sources (RAG)", lines=3)

        def on_ask(q, prompt_text, model, prompt_on, rag_on):
            ans, src, m = engine.answer(
                question=q,
                system_prompt=prompt_text or "",
                model_choice=model,
                use_prompt=bool(prompt_on),
                use_rag=bool(rag_on),
            )
            return ans, src, metrics_to_markdown(m)

        submit.click(
            fn=on_ask,
            inputs=[question, preprompt, model_choice, use_prompt, use_rag],
            outputs=[answer, sources, metrics],
        )
        question.submit(
            fn=on_ask,
            inputs=[question, preprompt, model_choice, use_prompt, use_rag],
            outputs=[answer, sources, metrics],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument(
        "--inbrowser",
        action="store_true",
        help="Try to open a local browser tab (only works on the same machine).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    engine = AssistantEngine(top_k=args.top_k, max_new_tokens=args.max_new_tokens)
    demo = build_ui(engine)
    demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=args.inbrowser,
    )


if __name__ == "__main__":
    main()
