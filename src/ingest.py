"""Corpus ingestion from text (with PDF fallback) and page-aware chunking."""

from __future__ import annotations

import glob
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.metadata import DocMetadata, build_doc_metadata

PAGE_MARKER_RE = re.compile(r"^--- page (\d+) ---\s*$", re.MULTILINE)
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
BROKEN_LIGATURE_RE = re.compile(r"\b([A-Za-z]*?(?:fi|fl))\s+([a-z]{2,})\b")
SI_TIER_RE = re.compile(
    r"^(?:\d+(?:/\d+)+\s*(?:lacs?|lakhs?|crore|crores)?|"
    r"\d+\s*(?:lacs?|lakhs?|crore|crores)|"
    r"[5-9]|\d{2,3}|\d{1,2}(?:,\d{2})+,\d{3})$",
    re.IGNORECASE,
)


@dataclass
class PageRecord:
    """Normalized text for a single 1-indexed document page."""

    doc_pdf: str
    page: int
    text: str
    aligned_text: str
    is_hindi_only: bool


@dataclass
class Chunk:
    """A retrievable text chunk tied to an exact PDF filename and 1-indexed page."""

    chunk_id: int
    doc_pdf: str
    page: int
    text: str
    aligned_text: str
    search_text: str
    meta: DocMetadata
    is_hindi_only: bool


def _clean_text(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse >2 consecutive blank lines while preserving table/line structure
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def unwrap_and_align_tables(raw: str) -> str:
    """Unwrap PDF soft-wrapped lines and pair vertical Sum Insured table columns."""
    text = unicodedata.normalize("NFKC", raw).replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = text.split("\n")
    joined: List[str] = []
    i = 0
    while i < len(raw_lines):
        cur_raw = raw_lines[i]
        cur = cur_raw.strip()
        trailing = cur_raw.endswith(" ")
        while i + 1 < len(raw_lines):
            nxt_raw = raw_lines[i + 1]
            nxt = nxt_raw.strip()
            if not nxt:
                break
            unclosed_paren = cur.count("(") > cur.count(")")
            if (trailing and not cur.endswith(":")) or nxt.startswith("(") or unclosed_paren:
                cur = f"{cur} {nxt}".strip()
                trailing = nxt_raw.endswith(" ")
                i += 1
            else:
                break
        joined.append(cur)
        i += 1

    out: List[str] = []
    idx = 0
    while idx < len(joined):
        ln = joined[idx]
        if re.match(r"^Sum Insured\b", ln, re.IGNORECASE) and idx + 3 < len(joined):
            j = idx + 1
            header_title = ln
            if j < len(joined) and re.match(r"^in\s+(?:lakhs|lacs|INR)", joined[j], re.IGNORECASE):
                header_title = f"{ln} {joined[j]}"
                j += 1
            headers: List[str] = []
            while j < len(joined) and SI_TIER_RE.match(joined[j]) and len(headers) < 12:
                headers.append(joined[j])
                j += 1
            if len(headers) >= 2:
                n = len(headers)
                out.append(f"{header_title} Columns: " + " | ".join(headers))
                idx = j
                while idx < len(joined):
                    if re.match(r"^\d{1,2}$", joined[idx]) and idx + 1 + n < len(joined):
                        sno = joined[idx]
                        label = joined[idx + 1]
                        vals = joined[idx + 2 : idx + 2 + n]
                        paired = " | ".join(f"{h}: {v}" for h, v in zip(headers, vals))
                        out.append(f"{sno}. {label} -> {paired}")
                        idx += 2 + n
                    elif (
                        idx + n < len(joined)
                        and not re.match(r"^\d{1,2}\.\s", joined[idx])
                        and len(joined[idx]) < 80
                    ):
                        label = joined[idx]
                        vals = joined[idx + 1 : idx + 1 + n]
                        if all(v and len(v) < 120 for v in vals):
                            paired = " | ".join(f"{h}: {v}" for h, v in zip(headers, vals))
                            out.append(f"{label} -> {paired}")
                            idx += 1 + n
                            break
                        break
                    else:
                        break
                continue
        out.append(ln)
        idx += 1

    aligned = "\n".join(out)
    aligned = re.sub(r"\n{3,}", "\n\n", aligned)
    return aligned.strip()


def make_search_text(text: str, meta: DocMetadata) -> str:
    """Build search-friendly text repairing PDF ligature space splits and adding metadata."""
    # Add repaired forms (e.g. 'specifi ed' -> 'specifi ed specified') without losing originals
    repaired_terms: List[str] = []
    for m in BROKEN_LIGATURE_RE.finditer(text):
        joined = f"{m.group(1)}{m.group(2)}"
        repaired_terms.append(joined)
    extra = (" " + " ".join(set(repaired_terms))) if repaired_terms else ""
    header = f"{meta.insurer} {meta.product_name} {meta.uin or ''} v{meta.version or ''}".strip()
    return f"{header}\n{text}{extra}"


def _is_mostly_hindi(text: str) -> bool:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return False
    dev_count = len(DEVANAGARI_RE.findall(text))
    ascii_alpha = sum(1 for c in non_ws if "a" <= c.lower() <= "z")
    return dev_count > 30 and ascii_alpha < 0.25 * len(non_ws)


def _split_text_pages(raw_text: str) -> List[Tuple[int, str, str]]:
    """Split a corpus/text file on '--- page N ---' markers."""
    matches = list(PAGE_MARKER_RE.finditer(raw_text))
    if not matches:
        cleaned = _clean_text(raw_text)
        aligned = unwrap_and_align_tables(raw_text)
        return [(1, cleaned, aligned)] if cleaned else []

    pages: List[Tuple[int, str, str]] = []
    for idx, m in enumerate(matches):
        page_num = int(m.group(1))
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        segment = raw_text[start:end]
        body = _clean_text(segment)
        aligned = unwrap_and_align_tables(segment)
        if body:
            pages.append((page_num, body, aligned))
    return pages


def _extract_pdf_pages(pdf_path: str) -> List[Tuple[int, str, str]]:
    """Fallback PDF extraction using PyMuPDF if text file is unavailable."""
    import fitz  # pymupdf

    pages: List[Tuple[int, str, str]] = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            raw_p = page.get_text("text")
            body = _clean_text(raw_p)
            aligned = unwrap_and_align_tables(raw_p)
            if body:
                pages.append((i, body, aligned))
    return pages


def _chunk_page(text: str, max_chars: int = 1000, overlap: int = 220) -> List[str]:
    """Split a long page into overlapping chunks at line/sentence boundaries."""
    if len(text) <= max_chars + 200:
        return [text]

    lines = text.split("\n")
    chunks: List[str] = []
    current_lines: List[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current_lines and current_len + line_len > max_chars:
            chunk_str = "\n".join(current_lines).strip()
            if chunk_str:
                chunks.append(chunk_str)
            # Keep tail lines as overlap
            overlap_lines: List[str] = []
            ov_len = 0
            for prev_line in reversed(current_lines):
                if ov_len + len(prev_line) + 1 > overlap and overlap_lines:
                    break
                overlap_lines.insert(0, prev_line)
                ov_len += len(prev_line) + 1
            current_lines = overlap_lines
            current_len = ov_len

        current_lines.append(line)
        current_len += line_len

    if current_lines:
        chunk_str = "\n".join(current_lines).strip()
        if chunk_str:
            chunks.append(chunk_str)

    # Guard against ultra-long single lines
    final_chunks: List[str] = []
    for ch in chunks:
        if len(ch) <= max_chars + 500:
            final_chunks.append(ch)
        else:
            step = max(400, max_chars - overlap)
            for start in range(0, len(ch), step):
                part = ch[start : start + max_chars].strip()
                if part:
                    final_chunks.append(part)
                if start + max_chars >= len(ch):
                    break
    return final_chunks


def load_corpus(
    corpus_dir: str,
    prefer_text: bool = True,
) -> Tuple[List[DocMetadata], List[Chunk], Dict[Tuple[str, int], PageRecord]]:
    """Load corpus documents, extract metadata, and build page-aligned chunks."""
    text_dir = os.path.join(corpus_dir, "text")
    pdf_dir = os.path.join(corpus_dir, "pdf")

    pdf_by_stem: Dict[str, str] = {}
    if os.path.isdir(pdf_dir):
        for p in sorted(glob.glob(os.path.join(pdf_dir, "*.pdf"))):
            fname = os.path.basename(p)
            stem = os.path.splitext(fname)[0].lower()
            pdf_by_stem[stem] = fname

    text_by_stem: Dict[str, str] = {}
    if os.path.isdir(text_dir):
        for t in sorted(glob.glob(os.path.join(text_dir, "*.txt"))):
            stem = os.path.splitext(os.path.basename(t))[0].lower()
            text_by_stem[stem] = t

    # Fallback: if corpus_dir directly contains .txt or .pdf files
    if not text_by_stem and not pdf_by_stem:
        for t in sorted(glob.glob(os.path.join(corpus_dir, "*.txt"))):
            stem = os.path.splitext(os.path.basename(t))[0].lower()
            text_by_stem[stem] = t
        for p in sorted(glob.glob(os.path.join(corpus_dir, "*.pdf"))):
            fname = os.path.basename(p)
            stem = os.path.splitext(fname)[0].lower()
            pdf_by_stem[stem] = fname

    all_stems = sorted(set(text_by_stem.keys()) | set(pdf_by_stem.keys()))
    if not all_stems:
        raise FileNotFoundError(f"No .txt or .pdf corpus files found under: {corpus_dir}")

    docs_meta: List[DocMetadata] = []
    chunks: List[Chunk] = []
    page_lookup: Dict[Tuple[str, int], PageRecord] = {}

    chunk_counter = 0
    for stem in all_stems:
        txt_path = text_by_stem.get(stem)
        doc_pdf = pdf_by_stem.get(stem)
        if not doc_pdf:
            base = os.path.splitext(os.path.basename(txt_path))[0] if txt_path else stem
            doc_pdf = f"{base}.pdf"

        pdf_path = os.path.join(pdf_dir, doc_pdf) if os.path.isdir(pdf_dir) else os.path.join(corpus_dir, doc_pdf)

        if prefer_text and txt_path and os.path.isfile(txt_path):
            with open(txt_path, "r", encoding="utf-8") as fh:
                raw_text = fh.read()
            raw_pages = _split_text_pages(raw_text)
            source_used = txt_path
        elif os.path.isfile(pdf_path):
            raw_pages = _extract_pdf_pages(pdf_path)
            source_used = pdf_path
        else:
            continue

        first_pages_text = "\n".join(body for _, body, _ in raw_pages[:3])
        meta = build_doc_metadata(doc_pdf=doc_pdf, source_path=source_used, first_pages_text=first_pages_text)
        docs_meta.append(meta)

        for page_num, body, aligned in raw_pages:
            hindi_only = _is_mostly_hindi(body)
            page_lookup[(doc_pdf, page_num)] = PageRecord(
                doc_pdf=doc_pdf,
                page=page_num,
                text=body,
                aligned_text=aligned,
                is_hindi_only=hindi_only,
            )
            for piece in _chunk_page(aligned):
                chunks.append(
                    Chunk(
                        chunk_id=chunk_counter,
                        doc_pdf=doc_pdf,
                        page=page_num,
                        text=piece,
                        aligned_text=piece,
                        search_text=make_search_text(piece, meta),
                        meta=meta,
                        is_hindi_only=hindi_only,
                    )
                )
                chunk_counter += 1

    return docs_meta, chunks, page_lookup
