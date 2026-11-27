#!/usr/bin/env python3
"""Answer JSON questions with TinyLlama + top-k RAG context from Chroma.

For each question: retrieve top-3 chunks, then prompt TinyLlama with
system prompt + retrieved texts + question. Order is preserved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chromadb
import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION = "math_refs_v1"


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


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


def retrieve(collection, embedder, question: str, k: int = 3) -> list[dict]:
    q_emb = embedder.encode([question], show_progress_bar=False).tolist()
    hit = collection.query(query_embeddings=q_emb, n_results=k)
    docs = hit["documents"][0]
    metas = hit["metadatas"][0]
    dists = hit.get("distances", [[None] * len(docs)])[0]
    out = []
    for doc, meta, dist in zip(docs, metas, dists):
        out.append({
            "text": doc,
            "source": meta.get("source", ""),
            "path": meta.get("path", ""),
            "page": meta.get("page", 0),
            "distance": dist,
        })
    return out


def format_instruction(system_prompt: str, contexts: list[dict], question: str) -> str:
    blocks = []
    for i, c in enumerate(contexts, 1):
        loc = c["source"]
        if c.get("page"):
            loc = f"{loc} p.{c['page']}"
        blocks.append(f"[{i}] ({loc})\n{c['text']}")
    context_block = "\n\n".join(blocks) if blocks else "(no context retrieved)"
    return (
        f"{system_prompt.strip()}\n\n"
        f"Use the following retrieved context when it helps. "
        f"If it is irrelevant, ignore it.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question:\n{question}"
    )


def chat(model, tokenizer, instruction: str, max_new_tokens: int = 256) -> str:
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
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--system-prompt",
        type=Path,
        default=report_dir / "tinyllama_prompt.md",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=report_dir / "chroma_db",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()

    if args.output is None:
        suffix = "finetuned" if args.model == "finetuned" else "base"
        args.output = (
            report_dir / "training_data" / f"math_qa_tinyllama_rag_{suffix}_answers.json"
        )

    with args.input.open() as f:
        data = json.load(f)
    if args.limit is not None:
        data = data[: args.limit]

    system_prompt = args.system_prompt.read_text(encoding="utf-8")
    device = pick_device(args.device)
    print(f"Device: {device}")
    print(f"Chroma: {args.persist_dir} / {COLLECTION}")

    embedder = SentenceTransformer(EMBED_MODEL, device=str(device))
    client = chromadb.PersistentClient(path=str(args.persist_dir))
    collection = client.get_collection(COLLECTION)
    print(f"Collection size: {collection.count()} chunks")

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
        contexts = retrieve(collection, embedder, question, k=args.top_k)
        instruction = format_instruction(system_prompt, contexts, question)
        answer = chat(model, tokenizer, instruction, max_new_tokens=args.max_new_tokens)
        results.append({
            "question": question,
            "answer": answer,
            "contexts": [
                {"source": c["source"], "page": c["page"], "text": c["text"]}
                for c in contexts
            ],
        })
        print(f"[{i + 1}/{len(data)}] {question[:80]}...")
        print(f"  sources: {[c['source'] for c in contexts]}")
        print(f"  -> {answer[:120]}")
        if (i + 1) % 5 == 0:
            save_results(results)

    if len(results) % 5 != 0:
        save_results(results)
    print(f"Done: {len(results)} answers in {args.output}")


if __name__ == "__main__":
    main()
