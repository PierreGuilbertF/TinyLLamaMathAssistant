#!/usr/bin/env python3
"""Parse math references, chunk, embed with MiniLM, store in local Chroma.

Corpus (from training_data/math_reference.md):
  - references/*.pdf
  - references/garrett_functional_analysis/**/*.pdf
  - references/numerical_computation_python/**/*.md

Excludes landing_pages/, sources/, archives, and metadata JSON.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import chromadb
import pdfplumber
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION = "math_refs_v1"
CHUNK_WORDS = 200
CHUNK_OVERLAP = 40
BATCH_SIZE = 64


def pick_files(refs_dir: Path) -> list[Path]:
    files: list[Path] = []
    files.extend(sorted(refs_dir.glob("*.pdf")))
    garrett = refs_dir / "garrett_functional_analysis"
    if garrett.is_dir():
        files.extend(sorted(garrett.rglob("*.pdf")))
    fnc = refs_dir / "numerical_computation_python"
    if fnc.is_dir():
        files.extend(sorted(fnc.rglob("*.md")))
    return files


def extract_units(path: Path, refs_dir: Path) -> list[dict]:
    """Return text units with metadata (one per PDF page, or one per MD file)."""
    rel = str(path.relative_to(refs_dir))
    units: list[dict] = []
    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = (page.extract_text() or "").strip()
                if text:
                    units.append({"source": path.name, "path": rel, "page": i + 1, "text": text})
    else:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            units.append({"source": path.name, "path": rel, "page": 0, "text": text})
    return units


def chunk_words(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start : start + size]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def chunk_units(units: list[dict]) -> list[dict]:
    out: list[dict] = []
    for u in units:
        for i, piece in enumerate(chunk_words(u["text"])):
            chunk_id = f"{u['path']}::p{u['page']}::c{i}"
            out.append({
                "id": hashlib.sha1(chunk_id.encode()).hexdigest(),
                "chunk_id": chunk_id,
                "source": u["source"],
                "path": u["path"],
                "page": u["page"],
                "text": piece,
            })
    return out


def main():
    report_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refs-dir",
        type=Path,
        default=report_dir / "training_data" / "references",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=report_dir / "training_data" / "chroma_math",
    )
    parser.add_argument("--limit-files", type=int, default=None)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Device for the embedder (use cpu to avoid contending with TinyLlama on MPS)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and recreate the collection before indexing",
    )
    args = parser.parse_args()

    files = pick_files(args.refs_dir)
    if args.limit_files is not None:
        files = files[: args.limit_files]
    print(f"Indexing {len(files)} files from {args.refs_dir}")

    units: list[dict] = []
    for path in files:
        try:
            units.extend(extract_units(path, args.refs_dir))
        except Exception as exc:
            print(f"  skip {path.name}: {exc}")
    chunks = chunk_units(units)
    total_source_words = sum(len(u["text"].split()) for u in units)
    total_chunk_words = sum(len(c["text"].split()) for c in chunks)
    print(
        f"Extracted {len(units)} text units → {len(chunks)} chunks | "
        f"source words={total_source_words:,} | "
        f"words in chunks (incl. overlap)={total_chunk_words:,}"
    )
    print(f"Chroma persist directory: {args.persist_dir.resolve()}")

    if args.device == "auto":
        import torch
        if torch.cuda.is_available():
            embed_device = "cuda"
        elif torch.backends.mps.is_available():
            embed_device = "mps"
        else:
            embed_device = "cpu"
    else:
        embed_device = args.device
    print(f"Loading embedder {EMBED_MODEL} on {embed_device}...")
    model = SentenceTransformer(EMBED_MODEL, device=embed_device)

    args.persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(args.persist_dir))
    if args.reset:
        try:
            client.delete_collection(COLLECTION)
            print(f"Deleted existing collection {COLLECTION}")
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        embeddings = model.encode([c["text"] for c in batch], show_progress_bar=False).tolist()
        collection.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings,
            metadatas=[
                {
                    "chunk_id": c["chunk_id"],
                    "source": c["source"],
                    "path": c["path"],
                    "page": c["page"],
                }
                for c in batch
            ],
        )
        done = min(start + BATCH_SIZE, len(chunks))
        print(f"  upserted {done}/{len(chunks)}")

    print(
        f"Done. Collection {COLLECTION!r} at {args.persist_dir.resolve()}\n"
        f"  chunks stored: {collection.count():,}\n"
        f"  source words:  {total_source_words:,}\n"
        f"  chunk words:   {total_chunk_words:,} (counts overlap twice)"
    )


if __name__ == "__main__":
    main()
