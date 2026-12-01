"""CLI entrypoint for the Health Insurance Policy Q&A Assistant."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from src.ingest import load_corpus
from src.llm_client import LLMClient
from src.qa_pipeline import answer_question
from src.retriever import HybridRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Health Insurance Policy Q&A Assistant")
    parser.add_argument("--corpus", required=True, help="Path to corpus directory (containing text/ and/or pdf/)")
    parser.add_argument("--questions", required=True, help="Path to input questions JSONL file")
    parser.add_argument("--out", required=True, help="Path to output answers JSONL file")
    parser.add_argument("--trace", required=True, help="Path to output trace JSONL file")
    parser.add_argument("--top-k", type=int, default=5, help="Number of passages to retrieve per question")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Validate paths and LLM configuration immediately before loading/embedding the corpus
    if not os.path.isdir(args.corpus):
        raise FileNotFoundError(f"Corpus directory not found: {args.corpus}")
    if not os.path.isfile(args.questions):
        raise FileNotFoundError(f"Questions file not found: {args.questions}")
    llm = LLMClient()
    llm.check_model_available()

    t_start = time.perf_counter()
    print(f"[init] Loading corpus from {args.corpus} ...", file=sys.stderr)
    docs_meta, chunks, page_lookup = load_corpus(args.corpus, prefer_text=True)
    print(
        f"[init] Loaded {len(docs_meta)} documents, {len(page_lookup)} pages, {len(chunks)} chunks.",
        file=sys.stderr,
    )

    print("[init] Building BM25 + all-MiniLM-L6-v2 hybrid index ...", file=sys.stderr)
    retriever = HybridRetriever(docs_meta=docs_meta, chunks=chunks, page_lookup=page_lookup)
    print(f"[init] Index ready in {time.perf_counter() - t_start:.2f}s.", file=sys.stderr)

    for out_path in (args.out, args.trace):
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

    with (
        open(args.questions, "r", encoding="utf-8") as qf,
        open(args.out, "w", encoding="utf-8") as af,
        open(args.trace, "w", encoding="utf-8") as tf,
    ):
        for line_num, raw_line in enumerate(qf, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            qid = f"line_{line_num}"
            try:
                item = json.loads(stripped)
                qid = str(item.get("id", qid))
                question = str(item["question"])
                res = answer_question(
                    question=question,
                    retriever=retriever,
                    llm=llm,
                    top_k=args.top_k,
                )
                ans_obj = {
                    "id": qid,
                    "answer": res["answer"],
                    "citations": res["citations"],
                }
                trace_obj = {
                    "id": qid,
                    "passages": res["passages"],
                }
                print(
                    f"[done] {qid} ({res['latency_sec']}s, {len(res['citations'])} citations)",
                    file=sys.stderr,
                )
            except Exception as exc:
                err_msg = f"Error processing question {qid}: {type(exc).__name__}: {exc}"
                print(f"[error] {err_msg}", file=sys.stderr)
                ans_obj = {
                    "id": qid,
                    "answer": err_msg,
                    "citations": [],
                }
                trace_obj = {
                    "id": qid,
                    "passages": [],
                    "error": err_msg,
                }

            af.write(json.dumps(ans_obj, ensure_ascii=False) + "\n")
            af.flush()
            tf.write(json.dumps(trace_obj, ensure_ascii=False) + "\n")
            tf.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
