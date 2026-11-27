#!/usr/bin/env python3
"""Run TinyLlama on a Q&A JSON dataset and save answers in order.

Supports the base Hugging Face model or a LoRA adapter from fine-tuning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def pick_device():
    """Prefer CUDA, then Metal (MPS), then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(mode: str, adapter_path: Path, device: torch.device):
    """Load base TinyLlama, optionally with a LoRA adapter on top."""
    tokenizer_src = adapter_path if mode == "finetuned" else MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    if mode == "finetuned":
        if not (adapter_path / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"No LoRA adapter found at {adapter_path}. "
                "Run finetune_tinyllama.py first, or pass --adapter."
            )
        model = PeftModel.from_pretrained(model, adapter_path)
        print(f"Loaded LoRA adapter from {adapter_path}")
    else:
        print(f"Loaded base model {MODEL_ID}")
    model = model.to(device)
    model.generation_config.max_length = None
    return model, tokenizer


def chat(model, tokenizer, prompt, system_prompt="", max_new_tokens=256):
    """Format prompt, generate, return only the new tokens as text."""
    instruction = f"{system_prompt.strip()}\n\n{prompt}" if system_prompt.strip() else prompt
    input_text = f"### Instruction:\n{instruction}\n### Response:\n"
    device = next(model.parameters()).device
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        gen = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    output = tokenizer.decode(gen[0][input_ids.shape[1] :], skip_special_tokens=True)
    for marker in ("### Instruction", "### Response", "### Test"):
        idx = output.find(marker)
        if idx != -1:
            output = output[:idx]
    return output.strip()


def main():
    report_dir = Path(__file__).resolve().parents[1]
    default_adapter = report_dir / "training_data" / "finetuned-tinyllama-math"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("base", "finetuned"),
        default="base",
        help="Use the original TinyLlama (base) or the LoRA fine-tune (finetuned)",
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=default_adapter,
        help="Path to the LoRA adapter directory (used when --model finetuned)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=report_dir / "training_data" / "math_qa_sft.json",
        help="JSON list of {question, ...} objects",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to write the ordered answers JSON",
    )
    parser.add_argument(
        "--system-prompt",
        type=Path,
        default=report_dir / "tinyllama_prompt.md",
        help="Markdown file prepended as context before each question",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of questions (for smoke tests)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    if args.output is None:
        suffix = "finetuned" if args.model == "finetuned" else "base"
        args.output = (
            report_dir / "training_data" / f"math_qa_tinyllama_{suffix}_answers.json"
        )

    with args.input.open() as f:
        data = json.load(f)
    if args.limit is not None:
        data = data[: args.limit]

    system_prompt = args.system_prompt.read_text(encoding="utf-8")
    print(f"Loaded system prompt from {args.system_prompt}")

    device = pick_device()
    print(f"Using device: {device}")
    model, tokenizer = load_model(args.model, args.adapter, device)

    def save_results(results):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"Saved {len(results)} answers to {args.output}")

    results = []
    for i, entry in enumerate(data):
        question = entry["question"]
        answer = chat(
            model,
            tokenizer,
            question,
            system_prompt=system_prompt,
            max_new_tokens=args.max_new_tokens,
        )
        results.append({"question": question, "answer": answer})
        print(f"[{i + 1}/{len(data)}] {question[:80]}...")
        print(f"  -> {answer[:120]}")
        if (i + 1) % 5 == 0:
            save_results(results)

    if len(results) % 5 != 0:
        save_results(results)
    print(f"Done processing: {len(results)} questions. Answer saved in {args.output}")


if __name__ == "__main__":
    main()
