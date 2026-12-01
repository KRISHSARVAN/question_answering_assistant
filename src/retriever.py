"""Hybrid BM25 + dense (all-MiniLM-L6-v2) retriever with desk-rule routing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.ingest import DEVANAGARI_RE, Chunk, PageRecord
from src.metadata import DocMetadata, QueryAnalysis, analyze_query

TOKEN_RE = re.compile(r"[a-z0-9₹%]+")
COMMA_NUM_RE = re.compile(r"(?<=\d),(?=\d)")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "her", "his", "i", "in", "is", "it", "its", "my", "of", "on", "or",
    "our", "she", "that", "the", "their", "them", "they", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "will", "with", "you", "your",
}
LIGHT_LEMMAS = {
    "lakhs": "lakh",
    "crores": "crore",
    "rooms": "room",
    "days": "day",
    "years": "year",
    "months": "month",
    "hours": "hour",
    "policies": "policy",
    "claims": "claim",
    "hospitals": "hospital",
    "categories": "category",
    "limits": "limit",
    "options": "option",
    "insurers": "insurer",
    "diseases": "disease",
    "expenses": "expense",
    "deductibles": "deductible",
    "benefits": "benefit",
    "conditions": "condition",
    "waiting": "wait",
    "periods": "period",
    "renewals": "renewal",
    "renewed": "renewal",
    "cancelling": "cancel",
    "cancelled": "cancel",
    "cancellation": "cancel",
}


def _tokenize(text: str) -> List[str]:
    cleaned = COMMA_NUM_RE.sub("", text.lower())
    tokens = TOKEN_RE.findall(cleaned)
    out: List[str] = []
    for t in tokens:
        t = LIGHT_LEMMAS.get(t, t)
        if (t not in STOPWORDS and len(t) > 1) or t in {"₹", "%"}:
            out.append(t)
    return out


@dataclass
class RetrievedPassage:
    """Ranked retrieved passage ready for tracing and LLM prompting."""

    doc_pdf: str
    page: int
    text: str
    prompt_text: str
    score: float
    doc_type: str


class HybridRetriever:
    """Combines BM25 lexical search, all-MiniLM-L6-v2 dense search, and metadata routing."""

    def __init__(
        self,
        docs_meta: List[DocMetadata],
        chunks: List[Chunk],
        page_lookup: Dict[Tuple[str, int], PageRecord],
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.docs_meta = docs_meta
        self.chunks = chunks
        self.page_lookup = page_lookup

        tokenized = [_tokenize(c.search_text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

        try:
            self.embed_model = SentenceTransformer(embed_model_name, device="cpu")
        except Exception:
            self.embed_model = SentenceTransformer(embed_model_name, device="cpu", local_files_only=True)
        self.embeddings = self.embed_model.encode(
            [c.search_text for c in chunks],
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

    def retrieve(self, question: str, top_k: int = 7) -> Tuple[QueryAnalysis, List[RetrievedPassage]]:
        """Retrieve top_k passages ordered best-match-first."""
        analysis = analyze_query(question, self.docs_meta)
        query_has_hindi = bool(DEVANAGARI_RE.search(question))

        # 1. BM25 scores
        q_tokens = _tokenize(question)
        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self.chunks), dtype=np.float32)

        # 2. Dense cosine similarity (embeddings are L2-normalized)
        q_emb = self.embed_model.encode(
            [question],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0].astype(np.float32)
        dense_scores = self.embeddings @ q_emb

        # Compute ranks over eligible chunks
        eligible_indices: List[int] = []
        for idx, ch in enumerate(self.chunks):
            if ch.is_hindi_only and not query_has_hindi:
                continue
            eligible_indices.append(idx)

        if not eligible_indices:
            eligible_indices = list(range(len(self.chunks)))

        # Rank orders (higher score = better rank 0, 1, 2...)
        bm25_order = sorted(eligible_indices, key=lambda i: float(bm25_scores[i]), reverse=True)
        dense_order = sorted(eligible_indices, key=lambda i: float(dense_scores[i]), reverse=True)

        bm25_rank = {idx: r for r, idx in enumerate(bm25_order)}
        dense_rank = {idx: r for r, idx in enumerate(dense_order)}

        # Reciprocal Rank Fusion + metadata routing multipliers
        rrf_k = 40.0
        scored: List[Tuple[int, float]] = []
        has_product_filter = bool(analysis.matched_product_keys)

        for idx in eligible_indices:
            ch = self.chunks[idx]
            rrf = (1.15 / (rrf_k + dense_rank[idx])) + (1.0 / (rrf_k + bm25_rank[idx]))

            mult = 1.0
            if has_product_filter:
                if ch.doc_pdf in analysis.preferred_docs:
                    mult = 1.65
                elif ch.doc_pdf in analysis.deprioritized_docs:
                    mult = 0.55
                elif ch.meta.doc_type == "irdai_regulation":
                    mult = 1.15 if analysis.include_irdai else 0.70
                else:
                    mult = 0.35
            else:
                if ch.meta.doc_type == "irdai_regulation" and analysis.include_irdai:
                    mult = 1.15

            scored.append((idx, rrf * mult))

        scored.sort(key=lambda x: x[1], reverse=True)

        # Select top_k, allowing up to 2 chunks per long page (so detached tables + clauses both survive)
        selected: List[Tuple[int, float]] = []
        page_counts: Dict[Tuple[str, int], int] = {}
        used_idx: Set[int] = set()

        def _try_add(idx: int, sc: float, max_per_page: int = 2) -> bool:
            ch = self.chunks[idx]
            key = (ch.doc_pdf, ch.page)
            if idx in used_idx:
                return False
            page_rec = self.page_lookup.get(key)
            is_compact = bool(page_rec and len(page_rec.aligned_text) <= 3200 and not page_rec.is_hindi_only)
            allowed = 1 if is_compact else max_per_page
            if page_counts.get(key, 0) >= allowed:
                return False
            used_idx.add(idx)
            page_counts[key] = page_counts.get(key, 0) + 1
            selected.append((idx, sc))
            return True

        # Reserve IRDAI slots when IRDAI rules/circulars are relevant
        irdai_reserve_cap = 1 if has_product_filter else 2
        irdai_reserved: List[Tuple[int, float]] = []
        if analysis.include_irdai:
            for idx, sc in scored:
                if self.chunks[idx].meta.doc_type == "irdai_regulation":
                    irdai_reserved.append((idx, sc))
                    if len(irdai_reserved) >= irdai_reserve_cap:
                        break

        # If multiple preferred docs exist (e.g. comparing 2 products or v1+v2), balance round-robin slots across them
        if len(analysis.preferred_docs) > 1:
            per_doc_cap = max(1, (top_k - len(irdai_reserved)) // len(analysis.preferred_docs))
            for _round in range(per_doc_cap):
                for doc_name in sorted(analysis.preferred_docs):
                    if len(selected) >= top_k:
                        break
                    for idx, sc in scored:
                        if self.chunks[idx].doc_pdf == doc_name and _try_add(idx, sc, max_per_page=2):
                            break

        policy_limit = top_k - len(irdai_reserved) if irdai_reserved else top_k
        for idx, sc in scored:
            if len(selected) >= policy_limit:
                break
            _try_add(idx, sc, max_per_page=2)

        for idx, sc in irdai_reserved:
            if len(selected) >= top_k:
                break
            _try_add(idx, sc, max_per_page=1)

        # Fill remaining slots if needed
        for idx, sc in scored:
            if len(selected) >= top_k:
                break
            _try_add(idx, sc, max_per_page=3)

        # Re-sort final selected list best-match-first by score
        selected.sort(key=lambda x: x[1], reverse=True)

        results: List[RetrievedPassage] = []
        for idx, sc in selected:
            ch = self.chunks[idx]
            page_rec = self.page_lookup.get((ch.doc_pdf, ch.page))
            # If the whole page is reasonably compact, give the LLM the full aligned page so detached tables stay intact!
            if page_rec and len(page_rec.aligned_text) <= 3200 and not page_rec.is_hindi_only:
                prompt_text = page_rec.aligned_text
            else:
                prompt_text = ch.aligned_text

            results.append(
                RetrievedPassage(
                    doc_pdf=ch.doc_pdf,
                    page=ch.page,
                    text=ch.text,
                    prompt_text=prompt_text,
                    score=round(float(sc), 6),
                    doc_type=ch.meta.doc_type,
                )
            )

        return analysis, results
