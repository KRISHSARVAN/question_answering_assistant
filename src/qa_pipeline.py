"""Grounded answer generation and strict citation verification."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from src.llm_client import LLMClient
from src.retriever import HybridRetriever, RetrievedPassage

SYSTEM_PROMPT = """You are a health insurance advisory desk assistant.
Answer the question using ONLY the provided document passages. Do not use any outside knowledge.

Rules you must follow:
1. Grounding: Every fact, number, waiting period, limit, or rule in your answer must come directly from the provided passages. Read carefully: e.g. "either A or B at a given point in time" means you CANNOT choose both A and B.
2. Linearized tables: In extracted document text, table columns often appear one after another vertically (e.g., first all Sum Insured column headers: 1st = "5", 2nd = "10/15/20/25" or "10 lacs", 3rd = "50/75/100/200"; then all row values in the exact same order: 1st value applies to 1st column, 2nd value applies to 2nd column, etc.). Align column position to value position carefully before answering.
3. Unanswerable questions: If the provided passages do NOT contain the exact facts needed to answer the question, respond ONLY with:
   {"reasoning": "The retrieved documents do not contain this information.", "answer": "The documents don't cover this.", "citation_ids": []}
   Important traps to reject as unanswerable:
   - Marketing awards (e.g. "Best Claim Settlement Company") do NOT answer claim settlement ratio questions.
   - Policy wordings and IRDAI regulations do NOT contain premium quotes, premium rate tables, or cheapest-insurer comparisons (do NOT use Life Insurance minimum sum assured tables or "Freeze Your Age" clauses to guess health insurance premiums!).
4. Edition rule: A customer is covered by the edition of their product in use when they bought or last renewed the policy (the last 4 digits of a product UIN indicate the financial year filed, e.g., 2223 = FY 2022-23). If no purchase/renewal date is given and multiple editions are relevant, check both.
5. IRDAI override rule: Where an IRDAI regulation and a policy wording disagree, the IRDAI regulation applies from the policy's first renewal after the regulation took effect (Regulations 2024 effective 2024-04-01; Master Circular dated 2024-05-29).
6. Reference date: Assume today's date is 1 December 2026.
7. Output format: Return ONLY a valid JSON object with three keys in this exact order:
   {"reasoning": "<brief 1-2 sentence check of applicable edition, IRDAI rule, and exact table column/clause alignment>", "answer": "<concise, direct answer without mentioning passage IDs like P1>", "citation_ids": ["P1", "P2"]}
   Put passage IDs ONLY in "citation_ids", never inside "answer". Do not invent passage IDs or filenames."""

NOT_COVERED_PATTERNS = (
    "documents don't cover this",
    "documents do not cover this",
    "not covered in the provided documents",
    "not mentioned in the provided documents",
    "no information in the provided documents",
    "cannot be answered from the provided documents",
)


def _format_passages_block(passages: List[RetrievedPassage], max_total_chars: int = 6800) -> str:
    blocks: List[str] = []
    used_chars = 0
    for idx, p in enumerate(passages, start=1):
        pid = f"P{idx}"
        header = f"[{pid}] Document: {p.doc_pdf} | Page: {p.page}"
        body = p.prompt_text.strip()
        # Keep each passage bounded while preserving full content when budget allows
        remaining = max_total_chars - used_chars
        if remaining <= 300:
            break
        if len(body) > min(2400, remaining):
            body = body[: min(2400, remaining)].rstrip() + "\n...[truncated]"
        block = f"{header}\n{body}"
        blocks.append(block)
        used_chars += len(block) + 2
    return "\n\n---\n\n".join(blocks)


def _parse_llm_json(raw_text: str) -> Dict[str, Any]:
    """Extract JSON object from LLM output, tolerating markdown fences or surrounding prose."""
    cleaned = raw_text.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1)

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Fallback: locate first '{' ... last '}'
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Final fallback: treat raw response as plain-text answer and extract [P1] tags if any
    pids = re.findall(r"\b(P\d+)\b", raw_text)
    return {"answer": raw_text.strip(), "citation_ids": pids}


def _resolve_citations(
    parsed: Dict[str, Any],
    passages: List[RetrievedPassage],
) -> Tuple[str, List[Dict[str, Any]]]:
    answer = str(parsed.get("answer", "")).strip()
    if not answer:
        answer = "The documents don't cover this."

    low_ans = answer.lower()
    if any(pat in low_ans for pat in NOT_COVERED_PATTERNS):
        return answer, []

    id_map = {f"P{i}": p for i, p in enumerate(passages, start=1)}
    valid_doc_pages = {(p.doc_pdf, p.page) for p in passages}

    citations: List[Dict[str, Any]] = []
    seen: set[Tuple[str, int]] = set()

    # 1. Preferred: citation_ids like ["P1", "P2"]
    raw_ids = parsed.get("citation_ids") or []
    if isinstance(raw_ids, str):
        raw_ids = re.findall(r"P\d+", raw_ids)
    if isinstance(raw_ids, list):
        for item in raw_ids:
            pid = str(item).strip().upper()
            if not pid.startswith("P") and pid.isdigit():
                pid = f"P{pid}"
            if pid in id_map:
                p = id_map[pid]
                key = (p.doc_pdf, p.page)
                if key not in seen:
                    seen.add(key)
                    citations.append({"doc": p.doc_pdf, "page": p.page})

    # 2. Also accept explicit {"doc": ..., "page": ...} if verified against retrieved passages
    if not citations and isinstance(parsed.get("citations"), list):
        for c in parsed["citations"]:
            if isinstance(c, dict):
                doc = str(c.get("doc", "")).strip()
                try:
                    page = int(c.get("page", 0))
                except (TypeError, ValueError):
                    continue
                if (doc, page) in valid_doc_pages and (doc, page) not in seen:
                    seen.add((doc, page))
                    citations.append({"doc": doc, "page": page})

    # 3. If the model mentioned [P1] inline in the answer text
    if not citations:
        for pid in re.findall(r"\b(P\d+)\b", answer):
            if pid in id_map:
                p = id_map[pid]
                key = (p.doc_pdf, p.page)
                if key not in seen:
                    seen.add(key)
                    citations.append({"doc": p.doc_pdf, "page": p.page})

    # Remove inline [P1] markers from final answer if any leaked in
    answer = re.sub(r"\s*\[P\d+(?:\s*,\s*P\d+)*\]", "", answer).strip()
    return answer, citations


def answer_question(
    question: str,
    retriever: HybridRetriever,
    llm: LLMClient,
    top_k: int = 7,
) -> Dict[str, Any]:
    """Run retrieval + grounded generation for a single question."""
    analysis, passages = retriever.retrieve(question, top_k=top_k)

    if not passages:
        return {
            "answer": "The documents don't cover this.",
            "citations": [],
            "passages": [],
            "model_calls": 0,
            "latency_sec": 0.0,
        }

    passages_block = _format_passages_block(passages)
    user_prompt = (
        f"Advisory Desk Context:\n{analysis.rule_context}\n\n"
        f"Question:\n{question}\n\n"
        f"Retrieved Passages:\n{passages_block}\n\n"
        "Respond with ONLY the JSON object {\"reasoning\": ..., \"answer\": ..., \"citation_ids\": [...]}."
    )

    raw_response, latency = llm.chat(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )

    parsed = _parse_llm_json(raw_response)
    answer, citations = _resolve_citations(parsed, passages)

    trace_passages = [
        {"doc": p.doc_pdf, "page": p.page, "text": p.text}
        for p in passages
    ]

    return {
        "answer": answer,
        "citations": citations,
        "passages": trace_passages,
        "model_calls": 1,
        "latency_sec": round(latency, 3),
    }
