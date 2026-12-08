#!/usr/bin/env python3
"""LoRA fine-tune TinyLlama on a math Q&A JSON dataset.

Same prompt format as Code/01-local_llm_finetune/train.py and run_tinyllama_qa.py.
Expects a JSON list of {question, answer, ...}.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def load_qa_rows(path: Path, limit: int | None = None) -> list[dict]:
    with path.open() as f:
        rows = json.load(f)
    if limit is not None:
        rows = rows[:limit]
    return [{"question": r["question"], "answer": r["answer"]} for r in rows]


def main():
    report_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=report_dir / "training_data" / "math_qa_sft_big_dataset.json",
    )
    parser.add_argument(
        "--eval-input",
        type=Path,
        default=report_dir / "training_data" / "math_qa_sft.json",
        help="Validation JSON dataset (same {question, answer} format).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=report_dir / "training_data" / "finetuned-tinyllama-math",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"Device: {device}")

    train_rows = load_qa_rows(args.input, args.limit)
    eval_rows = load_qa_rows(args.eval_input, args.eval_limit)
    print(f"Training on {len(train_rows)} examples from {args.input}")
    print(f"Validating on {len(eval_rows)} examples from {args.eval_input}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    model.generation_config.max_length = None
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=4,
            lora_alpha=8,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"],
        ),
    )
    model.print_trainable_parameters()

    def preprocess(example):
        # Loss is computed only on answer tokens (question / prompt masked with -100).
        prompt = (
            f"### Instruction:\n{example['question']}\n"
            f"### Response:\n"
        )
        answer = f"{example['answer']}{tokenizer.eos_token}"

        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + answer_ids

        if len(input_ids) > args.max_length:
            input_ids = input_ids[: args.max_length]

        attention_mask = [1] * len(input_ids)
        pad_len = args.max_length - len(input_ids)
        if pad_len > 0:
            pad_id = tokenizer.pad_token_id
            input_ids = input_ids + [pad_id] * pad_len
            attention_mask = attention_mask + [0] * pad_len

        prompt_len = min(len(prompt_ids), args.max_length)
        labels = [
            -100 if (i < prompt_len or attention_mask[i] == 0) else tok
            for i, tok in enumerate(input_ids)
        ]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    train_ds = Dataset.from_list(train_rows).map(
        preprocess, remove_columns=["question", "answer"]
    )
    eval_ds = Dataset.from_list(eval_rows).map(
        preprocess, remove_columns=["question", "answer"]
    )
    train_ds.set_format(type="torch")
    eval_ds.set_format(type="torch")

    steps_per_epoch = max(1, math.ceil(len(train_ds) / args.batch_size))
    eval_steps = max(1, steps_per_epoch // 8)
    print(
        f"Steps/epoch: {steps_per_epoch}; "
        f"eval every {eval_steps} steps (~1/8 epoch)"
    )

    args.output.mkdir(parents=True, exist_ok=True)
    train_args = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_strategy="steps",
        logging_steps=eval_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="epoch",
        report_to="none",
        fp16=device.type == "cuda",
        use_cpu=device.type == "cpu",
    )

    trainer = Trainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=train_args,
    )
    train_result = trainer.train()

    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)

    eval_losses = [
        entry["eval_loss"]
        for entry in trainer.state.log_history
        if "eval_loss" in entry
    ]
    metrics_path = args.output / "training_metrics.json"
    metrics = {
        "train_runtime": train_result.metrics.get("train_runtime"),
        "train_loss": train_result.metrics.get("train_loss"),
        "final_eval_loss": eval_losses[-1] if eval_losses else None,
        "log_history": trainer.state.log_history,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"Final train loss: {metrics['train_loss']}")
    print(f"Final eval loss: {metrics['final_eval_loss']}")
    print(f"Saved LoRA adapter to {args.output}")
    print(f"Saved training metrics to {metrics_path}")


if __name__ == "__main__":
    main()
