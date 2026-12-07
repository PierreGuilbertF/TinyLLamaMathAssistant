"""Inference engine with cached models and performance metrics."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION = "math_refs_v1"

REPORT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PROMPT_PATH = REPORT_DIR / "tinyllama_prompt.md"
DEFAULT_ADAPTER = REPORT_DIR / "training_data" / "finetuned-tinyllama-math"
DEFAULT_CHROMA = REPORT_DIR / "chroma_db"


@dataclass
class Metrics:
    latency_s: float | None = None
    ttft_s: float | None = None
    generation_throughput_tok_s: float | None = None
    request_throughput_req_s: float | None = None
    ram_gb: float | None = None
    vram_gb: float | None = None
    retrieval_latency_s: float | None = None

    def as_display_dict(self) -> dict[str, str]:
        def fmt(value: float | None, unit: str, digits: int = 3) -> str:
            if value is None:
                return "n/a"
            return f"{value:.{digits}f} {unit}"

        return {
            "Latency": fmt(self.latency_s, "s"),
            "TTFT": fmt(self.ttft_s, "s"),
            "Generation throughput": fmt(self.generation_throughput_tok_s, "tok/s", 2),
            "Request throughput": fmt(self.request_throughput_req_s, "req/s", 3),
            "RAM": fmt(self.ram_gb, "Go", 2),
            "VRAM": fmt(self.vram_gb, "Go", 2),
            "Retrieval latency": fmt(self.retrieval_latency_s, "s"),
        }


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_default_prompt() -> str:
    if DEFAULT_PROMPT_PATH.exists():
        return DEFAULT_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return ""


def _memory_gb() -> tuple[float | None, float | None]:
    ram_gb = None
    if psutil is not None:
        ram_gb = psutil.Process().memory_info().rss / (1024**3)
    vram_gb = None
    if torch.cuda.is_available():
        vram_gb = torch.cuda.memory_allocated() / (1024**3)
    return ram_gb, vram_gb


def _trim_output(text: str) -> str:
    for marker in ("### Instruction", "### Response", "### Test"):
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]
    return text.strip()


class AssistantEngine:
    """Lazy-loads TinyLlama (base/finetuned) and optional Chroma RAG."""

    def __init__(
        self,
        adapter_path: Path = DEFAULT_ADAPTER,
        chroma_dir: Path = DEFAULT_CHROMA,
        top_k: int = 3,
        max_new_tokens: int = 256,
    ):
        self.adapter_path = Path(adapter_path)
        self.chroma_dir = Path(chroma_dir)
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.device = pick_device()

        self._model_mode: str | None = None
        self._model = None
        self._tokenizer = None

        self._rag_ready = False
        self._embedder = None
        self._collection = None

    def ensure_model(self, mode: str) -> None:
        mode = "finetuned" if mode == "finetuned" else "base"
        if self._model is not None and self._model_mode == mode:
            return

        # Free previous weights before loading another variant.
        self._model = None
        self._tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tokenizer_src = self.adapter_path if mode == "finetuned" else MODEL_ID
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
        if mode == "finetuned":
            if not (self.adapter_path / "adapter_config.json").exists():
                raise FileNotFoundError(
                    f"No LoRA adapter found at {self.adapter_path}."
                )
            model = PeftModel.from_pretrained(model, self.adapter_path)
        model = model.to(self.device)
        model.eval()
        model.generation_config.max_length = None

        self._tokenizer = tokenizer
        self._model = model
        self._model_mode = mode

    def ensure_rag(self) -> None:
        if self._rag_ready:
            return
        import chromadb
        from sentence_transformers import SentenceTransformer

        self._embedder = SentenceTransformer(EMBED_MODEL, device=str(self.device))
        client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = client.get_collection(COLLECTION)
        self._rag_ready = True

    def retrieve(self, question: str) -> tuple[list[dict], float]:
        self.ensure_rag()
        t0 = time.perf_counter()
        q_emb = self._embedder.encode([question], show_progress_bar=False).tolist()
        hit = self._collection.query(query_embeddings=q_emb, n_results=self.top_k)
        retrieval_s = time.perf_counter() - t0

        docs = hit["documents"][0]
        metas = hit["metadatas"][0]
        dists = hit.get("distances", [[None] * len(docs)])[0]
        contexts = []
        for doc, meta, dist in zip(docs, metas, dists):
            contexts.append(
                {
                    "text": doc,
                    "source": meta.get("source", ""),
                    "page": meta.get("page", 0),
                    "distance": dist,
                }
            )
        return contexts, retrieval_s

    @staticmethod
    def format_instruction(
        question: str,
        system_prompt: str,
        use_prompt: bool,
        contexts: list[dict] | None,
    ) -> str:
        parts: list[str] = []
        if use_prompt and system_prompt.strip():
            parts.append(system_prompt.strip())
        if contexts is not None:
            blocks = []
            for i, c in enumerate(contexts, 1):
                loc = c["source"]
                if c.get("page"):
                    loc = f"{loc} p.{c['page']}"
                blocks.append(f"[{i}] ({loc})\n{c['text']}")
            context_block = "\n\n".join(blocks) if blocks else "(no context retrieved)"
            parts.append(
                "Use the following retrieved context when it helps. "
                "If it is irrelevant, ignore it.\n\n"
                f"Context:\n{context_block}"
            )
            parts.append(f"Question:\n{question}")
        else:
            parts.append(question)
        return "\n\n".join(parts)

    def generate(self, instruction: str) -> tuple[str, float, float, int]:
        """Generate answer; returns text, TTFT seconds, generation seconds, new token count."""
        assert self._model is not None and self._tokenizer is not None
        tokenizer = self._tokenizer
        model = self._model

        input_text = f"### Instruction:\n{instruction}\n### Response:\n"
        input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(self.device)
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs = dict(
            input_ids=input_ids,
            max_new_tokens=self.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            streamer=streamer,
        )

        def _run_generate():
            with torch.no_grad():
                model.generate(**gen_kwargs)

        ttft_s: float | None = None
        t_start = time.perf_counter()
        thread = threading.Thread(target=_run_generate)
        thread.start()

        chunks: list[str] = []
        for piece in streamer:
            if ttft_s is None:
                ttft_s = time.perf_counter() - t_start
            chunks.append(piece)
        thread.join()
        t_end = time.perf_counter()

        text = _trim_output("".join(chunks))
        # Approximate generated token count from the decoded text.
        n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
        gen_s = max(t_end - t_start, 1e-9)
        return text, (ttft_s if ttft_s is not None else gen_s), gen_s, n_tokens

    def answer(
        self,
        question: str,
        system_prompt: str,
        model_choice: str,
        use_prompt: bool,
        use_rag: bool,
    ) -> tuple[str, str, Metrics]:
        if not question.strip():
            empty = Metrics()
            return "", "Ask a question first.", empty

        mode = "finetuned" if model_choice == "finetuned" else "base"
        self.ensure_model(mode)

        t0 = time.perf_counter()
        retrieval_s = None
        contexts = None
        context_note = ""
        if use_rag:
            contexts, retrieval_s = self.retrieve(question.strip())
            context_note = "\n".join(
                f"- {c['source']}" + (f" p.{c['page']}" if c.get("page") else "")
                for c in contexts
            )

        instruction = self.format_instruction(
            question.strip(), system_prompt, use_prompt, contexts
        )

        answer, ttft_s, gen_s, n_tokens = self.generate(instruction)
        latency_s = time.perf_counter() - t0

        ram_gb, vram_gb = _memory_gb()
        metrics = Metrics(
            latency_s=latency_s,
            ttft_s=ttft_s,
            generation_throughput_tok_s=(n_tokens / gen_s) if gen_s > 0 else None,
            request_throughput_req_s=(1.0 / latency_s) if latency_s > 0 else None,
            ram_gb=ram_gb,
            vram_gb=vram_gb,
            retrieval_latency_s=retrieval_s,
        )

        sources = context_note if context_note else "(RAG disabled)"
        return answer, sources, metrics


def metrics_to_markdown(metrics: Metrics) -> str:
    rows = [
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for key, value in metrics.as_display_dict().items():
        rows.append(f"| {key} | {value} |")
    return "\n".join(rows)


def metrics_as_dict(metrics: Metrics) -> dict:
    return asdict(metrics)
