#!/usr/bin/env python3
"""LoRA fine-tune TinyLlama on a math Q&A JSON dataset.

Same prompt format as Code/01-local_llm_finetune/train.py and run_tinyllama_qa.py.
Expects a JSON list of {question, answer, ...}.
"""

from __future__ import annotations

import argparse
import json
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


def main():
    report_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=report_dir / "training_data" / "math_qa_sft_big_dataset.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=report_dir / "training_data" / "finetuned-tinyllama-math",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"Device: {device}")

    with args.input.open() as f:
        rows = json.load(f)
    if args.limit is not None:
        rows = rows[: args.limit]
    print(f"Training on {len(rows)} examples from {args.input}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    model.generation_config.max_length = None
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        ),
    )
    model.print_trainable_parameters()

    def preprocess(example):
        text = (
            f"### Instruction:\n{example['question']}\n"
            f"### Response:\n{example['answer']}{tokenizer.eos_token}"
        )
        enc = tokenizer(text, truncation=True, padding="max_length", max_length=args.max_length)
        enc["labels"] = [
            tok if mask == 1 else -100
            for tok, mask in zip(enc["input_ids"], enc["attention_mask"])
        ]
        return enc

    ds = Dataset.from_list(
        [{"question": r["question"], "answer": r["answer"]} for r in rows]
    ).map(preprocess, remove_columns=["question", "answer"])
    ds.set_format(type="torch")

    args.output.mkdir(parents=True, exist_ok=True)
    train_args = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        fp16=device.type == "cuda",
        use_cpu=device.type == "cpu",
    )

    trainer = Trainer(model=model, train_dataset=ds, args=train_args)
    trainer.train()

    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved LoRA adapter to {args.output}")


if __name__ == "__main__":
    main()
