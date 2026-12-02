# Health Insurance Policy Q&A Assistant

A local, CPU-only retrieval-augmented Q&A assistant for health insurance policy wordings and IRDAI regulatory documents.

## Setup & Run (Windows / Python 3.12)

```powershell
pip install -r requirements.txt

# Ensure your chosen Ollama model is pulled first, e.g.:
# ollama pull gemma3:4b
$env:LLM_BASE_URL = "http://localhost:11434"
$env:LLM_MODEL = "gemma3:4b"   # e.g., "gemma3:4b", "gemma3:1b", or "llama3:latest"

python run.py --corpus ./corpus --questions ./questions_practice.jsonl --out ./answers.jsonl --trace ./trace.jsonl
```

## Model Tested With
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (CPU, L2-normalized)
- **Local LLM:** Tested end-to-end with Ollama `llama3:latest` (`http://localhost:11434`); compatible with any small Gemma model via `LLM_MODEL` and `LLM_BASE_URL` (uses `/v1/chat/completions` with `/api/chat` fallback).

## Main Design Choices & Why
- **Text Corpus First (`corpus/text/`) with PDF Fallback:** Uses UTF-8 `corpus/text/*.txt` with `--- page N ---` markers for fast, exact page alignment (falling back to PyMuPDF `corpus/pdf/` if text files are absent). Applies Unicode NFKC normalization (`ﬁ`/`ﬀ` ligatures), repairs split-ligature tokens in search text, and filters out pure-Devanagari Gazette pages (pp. 1–20) for English queries while keeping page numbers exact.
- **Linearized Table Reconstruction:** Joins PDF soft-wrapped lines and pairs vertical `Sum Insured` column headers with their corresponding row values before prompting, preventing small models from misaligning multi-tier benefit tables.
- **Metadata & Desk-Rule Routing (`src/metadata.py`):** Dynamically parses insurer, product, edition (`v1`/`v2`), UIN filing financial year (last 4 UIN digits), and IRDAI effective dates (`2024-04-01` Gazette, `2024-05-29` Master Circular). Simulates annual renewals up to `1 December 2026` when continuous/yearly renewal is stated, selects the active edition, and keeps IRDAI regulations in scope so regulatory overrides are applied.
- **Hybrid Retrieval (`src/retriever.py`):** Combines `BM25Okapi` (with light domain lemmatization and Indian comma-number normalization) and `all-MiniLM-L6-v2` dense cosine similarity via Reciprocal Rank Fusion (RRF), plus metadata routing boosts and reserved IRDAI slots.
- **Grounded Citation Verification (`src/qa_pipeline.py`):** Prompts the model to return JSON with `reasoning`, `answer`, and passage IDs (`["P1", ...]`), mapping IDs deterministically to exact `(doc, page)` pairs and returning `"The documents don't cover this."` with `citations: []` when unsupported.

## Performance & Cost
- **Index Build Time:** ~50–75s once at startup on CPU (~431 pages / ~2,248 chunks).
- **Model Calls per Question:** **1 LLM call** per question (`temperature=0.0`, `max_tokens=380`).
- **Latency per Question:** ~90–140s on CPU with `llama3:latest` (8B); expected to be faster (~15–45s) with smaller Gemma models (`1B`–`4B`).

## What I'd Improve With More Time
- Parse complex multi-column tables directly from `corpus/pdf/` using `pdfplumber` / PyMuPDF `find_tables()` to merge structured Markdown tables alongside `corpus/text/`.
- Add a lightweight cross-encoder reranker (e.g., `ms-marco-MiniLM-L-6-v2`) and a second-pass self-check for numerical/date edge cases.
- Cache corpus embeddings keyed by corpus file hashes across runs (while still building cleanly from `--corpus` on first run).

## Time Spent
- ~3.5 hours total (corpus inspection, ingestion & table alignment, desk-rule router, hybrid retriever, grounded QA pipeline, and verification).
