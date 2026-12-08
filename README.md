# TinyLlama Math Assistant

A local mathematical assistant developed as part of the University of Geneva (UNIGE) continuing education course **Managing and Evaluating Generative AI Systems**, October 2026, for the microcertification project.

The project investigates a practical question: **to what extent can a small language model be adapted into a mathematics assistant using prompting, retrieval-augmented generation (RAG) and fine-tuning?**

The aim was to explore these methods under limited computing resources, using TinyLlama rather than a large hosted model. The repository includes the [course report](report/report.pdf), the implementation, a Gradio interface and experimental results.

## Approach

The assistant uses `TinyLlama/TinyLlama-1.1B-Chat-v1.0` and supports five configurations:

| Configuration | Description |
| --- | --- |
| Original | TinyLlama without the additional mathematics prompt |
| Prompted | TinyLlama with instructions for mathematical answers |
| Prompted + RAG | The prompt is enriched with passages retrieved from mathematical references |
| Prompted + fine-tuned | TinyLlama with a LoRA adapter trained on mathematical question–answer pairs |
| Prompted + RAG + fine-tuned | Retrieval and the LoRA adapter are combined |

The RAG pipeline splits documents into chunks of up to 200 words with a 40-word overlap within each text unit. It embeds them with `sentence-transformers/all-MiniLM-L6-v2` and stores them in ChromaDB. At inference time, the three nearest chunks are added to the context by default.

The fine-tuning script uses LoRA on the query and value projections, with rank 4, alpha 8 and dropout 0.1. Its defaults are three epochs, a learning rate of `1e-5` and a batch size of 8. The current implementation masks prompt and padding tokens so that the loss applies only to the response.

## Results

Responses were evaluated with GPT-6.2 Astra using the rubric documented in the report. The five labels are **off-topic**, **hallucination**, **incorrect**, **correct but incomplete** and **correct**.

![Answer quality across TinyLlama configurations](report/figures/math_qa_correct_vs_incorrect.png)

In the figure, **Correct** combines fully correct and correct but incomplete answers. The table separates them:

| Configuration | Evaluated answers | Fully correct | Correct including incomplete |
| --- | ---: | ---: | ---: |
| Original | 200 | 2.0% | 4.0% |
| Prompted | 200 | 0.5% | 1.0% |
| Prompted + RAG | 200 | 0.7% | 2.7% |
| Prompted + fine-tuned | 200 | 4.0% | 15.5% |
| Prompted + RAG + fine-tuned | 200 | 5.0% | 17.5% |

Fine-tuning is associated with more answers classified as correct or incomplete and with shorter responses. Nevertheless, **the tested configurations did not achieve the mathematical reliability needed for a dependable assistant**. Retrieved passages can be relevant while the generated answer changes a hypothesis or a quantifier. Mathematical answers should be checked against the original sources.

## Run the local interface

### Requirements

- Python 3.10 or newer, with virtual environment support.
- Git, `make`, `curl` and `tar` for the quick-start commands below.
- Internet access for the first dependency, model and index downloads.
- Enough memory and disk space for the model, dependencies and document index. Actual use depends on the device and configuration; the model weight size alone is not the total memory requirement.

The commands below target macOS and Linux. Windows users can use WSL. The code automatically prefers CUDA, then Apple Silicon MPS, and otherwise CPU. CPU inference is supported but may be slower.

### Download and launch

```bash
git clone https://github.com/PierreGuilbertF/TinyLLamaMathAssistant.git
cd TinyLLamaMathAssistant
make run
```

The Makefile:

1. Creates a `.venv` environment if needed and installs the root `requirements.txt`.
2. Attempts to download the prebuilt Chroma index from the `chroma-v1` GitHub release if `report/chroma_db/chroma.sqlite3` is absent.
3. Starts Gradio and attempts to open the interface in your browser.

Open **http://127.0.0.1:7860** if the browser does not open automatically. The first model request can take longer because weights are loaded and, when necessary, downloaded from Hugging Face. No paid LLM API key is needed to use the local assistant.

To use a different port:

```bash
make run PORT=7861
```

Stop the server with `Ctrl+C` in the terminal.

### Using the interface

![Local Gradio interface](report/figures/gradio_ui.png)

1. Select **Original** or **Fine-tuned**.
2. Enable or disable **Use prompt** and **Use RAG**.
3. Edit the preprompt if desired, enter a mathematical question and click **Ask**.
4. Inspect the answer, retrieved source references and request metrics.

For example: “State the dominated convergence theorem, including all hypotheses.”

The interface reports latency, an approximate time to first streamed output, generation rate, process RAM and CUDA memory where available. These are per-request diagnostics, not a concurrent-load benchmark.

Fine-tuned mode requires the adapter and tokenizer files under `report/training_data/finetuned-tinyllama-math/`. RAG requires a populated Chroma index under `report/chroma_db/`, containing the collection `math_refs_v1`.

### Launch without downloading the RAG index

If the release asset is unavailable, or you only want to try the model without RAG, install the dependencies and start the interface directly:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python report/code/ui/app.py --inbrowser
```

Keep **Use RAG** disabled until an index is available. Select **Original** if the LoRA adapter is missing. On first launch, these options allow you to use the base model without preparing the mathematical corpus.

### Build the RAG index locally

If the reference documents are available under `report/training_data/references/`, build the index with:

```bash
.venv/bin/python -m pip install -r report/code/requirements-rag.txt
.venv/bin/python report/code/build_rag_index.py --device cpu
```

The indexer reads top-level reference PDFs, the Garrett PDF collection and the numerical-computation Markdown collection. It writes to `report/chroma_db/` by default. Indexing a large corpus can take time. Keep the source documents' licence and attribution notices when using or distributing them.

### Train a LoRA adapter

Training is optional for using an existing adapter. To run the provided training script with the datasets in their default locations:

```bash
.venv/bin/python -m pip install datasets
.venv/bin/python report/code/finetune_tinyllama.py
```

The script expects `math_qa_sft_big_dataset.json` and `math_qa_sft.json` under `report/training_data/`. It saves the adapter, tokenizer and training metrics to `report/training_data/finetuned-tinyllama-math/`. This uses the same destination as the supplied adapter; use `--output` to preserve an existing run. Before a new experiment, establish disjoint training and evaluation sets, including related question variants.

## Repository guide

| Path | Contents |
| --- | --- |
| [report/report.pdf](report/report.pdf) | Course report, methodology and discussion |
| [report/code/ui/app.py](report/code/ui/app.py) | Gradio interface |
| [report/code/ui/engine.py](report/code/ui/engine.py) | Model loading, retrieval, generation and metrics |
| [report/code/build_rag_index.py](report/code/build_rag_index.py) | Document extraction, chunking and indexing |
| [report/code/finetune_tinyllama.py](report/code/finetune_tinyllama.py) | LoRA training and validation |
| [report/code/run_tinyllama_qa.py](report/code/run_tinyllama_qa.py) | Generate answers without RAG |
| [report/code/run_tinyllama_rag_qa.py](report/code/run_tinyllama_rag_qa.py) | Generate answers with retrieved context |
| [report/training_data/](report/training_data/) | Datasets, evaluation files and adapter |
| [report/figures/](report/figures/) | Diagrams and result figures |

## Author

**Pierre Guilbert** · [ORCID](https://orcid.org/0009-0002-1582-4435) · [spguilbert@gmail.com](mailto:spguilbert@gmail.com)

This is an individual course project. It is not an official UNIGE mathematical advice service.
