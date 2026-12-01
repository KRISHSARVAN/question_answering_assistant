"""Document metadata extraction, UIN dating, and advisory desk rule analysis."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional, Set, Tuple

REFERENCE_DATE = date(2026, 12, 1)

# Effective dates of IRDAI regulatory documents in the corpus
IRDAI_REGULATION_DATES = {
    "gazette": date(2024, 4, 1),          # IRDAI (Insurance Products) Regulations, 2024
    "master_circular": date(2024, 5, 29), # Master Circular on Health Insurance Business
}

UIN_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{5,8}\d{4,6}V(\d{2})(\d{2})(\d{2}))(?![A-Z0-9])")
VERSION_TAG_RE = re.compile(r"(?:^|[_-])v(\d+)(?:[_-]|$)", re.IGNORECASE)

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


@dataclass
class DocMetadata:
    """Metadata describing a single corpus document."""

    doc_pdf: str
    source_path: str
    doc_type: str  # "policy" or "irdai_regulation"
    insurer: str
    product_name: str
    product_key: str
    version: Optional[int]
    uin: Optional[str]
    filing_fy: Optional[str]
    fy_start: Optional[date]
    fy_end: Optional[date]
    effective_date: Optional[date]
    aliases: List[str] = field(default_factory=list)


@dataclass
class QueryAnalysis:
    """Extracted entities, temporal signals, and routing guidance for a query."""

    matched_product_keys: Set[str]
    preferred_docs: Set[str]
    deprioritized_docs: Set[str]
    include_irdai: bool
    has_temporal_info: bool
    rule_context: str


def _normalize_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _parse_uin(text: str) -> Tuple[Optional[str], Optional[int], Optional[str], Optional[date], Optional[date]]:
    match = UIN_RE.search(text)
    if not match:
        return None, None, None, None, None
    uin = match.group(1)
    ver = int(match.group(2))
    yy1 = int(match.group(3))
    yy2 = int(match.group(4))
    start_year = 2000 + yy1
    end_year = 2000 + yy2
    fy_label = f"{start_year}-{yy2:02d}"
    return uin, ver, fy_label, date(start_year, 4, 1), date(end_year, 3, 31)


def _split_camel(name: str) -> str:
    # Split CamelCase and digits nicely: CareSupreme -> Care Supreme, ReAssure2.0 -> ReAssure 2.0
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)
    s = s.replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def build_doc_metadata(doc_pdf: str, source_path: str, first_pages_text: str) -> DocMetadata:
    """Infer structured metadata from a document's filename and opening pages."""
    stem = os.path.splitext(doc_pdf)[0]
    lower_stem = stem.lower()

    if lower_stem.startswith("irdai") or "irdai" in lower_stem:
        effective = IRDAI_REGULATION_DATES["gazette"]
        if "master-circular" in lower_stem or "master_circular" in lower_stem:
            effective = IRDAI_REGULATION_DATES["master_circular"]
            prod_name = "IRDAI Master Circular on Health Insurance Business (2024-05-29)"
            aliases = ["irdai", "master circular", "health insurance business"]
        else:
            prod_name = "IRDAI (Insurance Products) Regulations, 2024"
            aliases = ["irdai", "insurance products regulations", "gazette"]
        return DocMetadata(
            doc_pdf=doc_pdf,
            source_path=source_path,
            doc_type="irdai_regulation",
            insurer="IRDAI",
            product_name=prod_name,
            product_key="irdai_regulation",
            version=None,
            uin=None,
            filing_fy="2024-25",
            fy_start=date(2024, 4, 1),
            fy_end=date(2025, 3, 31),
            effective_date=effective,
            aliases=aliases,
        )

    parts = stem.split("_")
    raw_insurer = parts[0] if len(parts) >= 1 else stem
    raw_product = parts[1] if len(parts) >= 2 else stem

    insurer = _split_camel(raw_insurer)
    # Normalize common insurer display names
    insurer_map = {
        "hdfcergo": "HDFC ERGO",
        "carehealth": "Care Health",
        "starhealth": "Star Health",
        "nivabupa": "Niva Bupa",
        "godigit": "Go Digit",
    }
    insurer_clean = insurer_map.get(raw_insurer.lower(), insurer)
    product_clean = _split_camel(raw_product)
    # Fix "my Optima Secure" / "Re Assure 2.0" spacing for aliases
    product_key = re.sub(r"[^a-z0-9]+", "", f"{raw_insurer}_{raw_product}".lower())

    uin, uin_ver, fy_label, fy_start, fy_end = _parse_uin(stem + " " + first_pages_text[:3000])
    ver_match = VERSION_TAG_RE.search(stem)
    version = int(ver_match.group(1)) if ver_match else uin_ver

    aliases = list({
        _normalize_token(f"{insurer_clean} {product_clean}"),
        _normalize_token(f"{raw_insurer} {raw_product}"),
        _normalize_token(product_clean),
        _normalize_token(raw_product),
    })
    # Add helpful natural-language product aliases
    if "starhealth" in raw_insurer.lower() and "assure" in raw_product.lower():
        aliases.extend(["star health assure", "star assure"])
    if "starhealth" in raw_insurer.lower() and "superstar" in raw_product.lower():
        aliases.extend(["star super star", "star superstar", "super star", "superstar"])
    if "nivabupa" in raw_insurer.lower() and "reassure" in raw_product.lower():
        aliases.extend(["niva bupa reassure 2 0", "niva bupa reassure", "reassure 2 0", "reassure"])
    if "carehealth" in raw_insurer.lower() and "caresupreme" in raw_product.lower():
        aliases.extend(["care health care supreme", "care supreme", "caresupreme"])
    if "hdfcergo" in raw_insurer.lower() and "optimasecure" in raw_product.lower():
        aliases.extend(["hdfc ergo my optima secure", "hdfc my optima secure", "my optima secure", "optima secure"])
    if "godigit" in raw_insurer.lower() and "supremecare" in raw_product.lower():
        aliases.extend(["go digit supreme care", "digit supreme care", "supreme care"])
    if uin:
        aliases.append(uin.lower())

    # Deduplicate non-empty aliases
    aliases = sorted({a for a in aliases if len(a) >= 4})

    return DocMetadata(
        doc_pdf=doc_pdf,
        source_path=source_path,
        doc_type="policy",
        insurer=insurer_clean,
        product_name=product_clean,
        product_key=product_key,
        version=version,
        uin=uin,
        filing_fy=fy_label,
        fy_start=fy_start,
        fy_end=fy_end,
        effective_date=fy_start,
        aliases=aliases,
    )


def _extract_dates_from_question(question: str) -> List[Tuple[str, date]]:
    """Extract explicit month-year or full dates mentioned in the question."""
    found: List[Tuple[str, date]] = []
    q_low = question.lower()

    # Pattern 1: DD Month YYYY or DD-MM-YYYY or YYYY-MM-DD
    for m in re.finditer(r"\b(\d{1,2})\s+([a-z]+)\s+(20\d{2})\b", q_low):
        day = int(m.group(1))
        month = MONTH_MAP.get(m.group(2))
        year = int(m.group(3))
        if month and 1 <= day <= 31:
            try:
                found.append((m.group(0), date(year, month, day)))
            except ValueError:
                pass

    # Pattern 2: Month YYYY (e.g., "January 2024", "May 2025")
    for m in re.finditer(r"\b([a-z]+)\s+(20\d{2})\b", q_low):
        month = MONTH_MAP.get(m.group(1))
        year = int(m.group(2))
        if month:
            found.append((m.group(0), date(year, month, 15)))

    # Pattern 3: Standalone year (2019..2026) if not already matched
    if not found:
        for m in re.finditer(r"\b(20(?:1\d|2[0-6]))\b", q_low):
            year = int(m.group(1))
            found.append((m.group(0), date(year, 7, 1)))

    # Pattern 4: Relative years ("2 years ago" -> ~2024-12-01 from reference 2026-12-01)
    for m in re.finditer(r"\b(\d+)\s+years?\s+ago\b", q_low):
        yrs = int(m.group(1))
        try:
            found.append((m.group(0), date(REFERENCE_DATE.year - yrs, REFERENCE_DATE.month, 1)))
        except ValueError:
            pass

    return found


def analyze_query(question: str, docs_meta: List[DocMetadata]) -> QueryAnalysis:
    """Match products, interpret temporal/edition rules, and build routing instructions."""
    q_norm = _normalize_token(question)
    q_low = question.lower()

    # 1. Match products via longest-alias-first scoring
    product_scores: dict[str, int] = {}
    for meta in docs_meta:
        if meta.doc_type != "policy":
            continue
        best = 0
        for alias in meta.aliases:
            if re.search(rf"\b{re.escape(alias)}\b", q_norm):
                best = max(best, len(alias))
        if best > 0:
            product_scores[meta.product_key] = max(product_scores.get(meta.product_key, 0), best)

    # Prefer the most specific product matches when multiple overlap (e.g. "star health assure" vs "assure")
    matched_product_keys: Set[str] = set()
    if product_scores:
        max_len = max(product_scores.values())
        for k, sc in product_scores.items():
            # Keep exact/strong matches (within 6 chars of longest match, or distinct insurer mentions)
            if sc >= max(6, max_len - 8):
                matched_product_keys.add(k)

    # 2. Temporal / Edition resolution
    extracted_dates = _extract_dates_from_question(question)
    renews_annually = bool(
        re.search(r"\brenew(?:ed|ing)?\s+(?:it\s+)?(?:every\s+year|annually|each\s+year)\b", q_low)
        or re.search(r"\bcontinuously\s+renewed\b", q_low)
    )
    has_temporal_info = bool(extracted_dates) or renews_annually or any(
        kw in q_low for kw in ["renew", "bought", "purchased", "inception", "version", "edition", "v1", "v2"]
    )

    # Project annual renewals up to REFERENCE_DATE when "renewed every year" is stated
    effective_dates = list(extracted_dates)
    if renews_annually and extracted_dates:
        earliest_label, earliest_date = min(extracted_dates, key=lambda x: x[1])
        cur = earliest_date
        while True:
            try:
                nxt = date(cur.year + 1, cur.month, cur.day)
            except ValueError:
                nxt = date(cur.year + 1, cur.month, 28)
            if nxt > REFERENCE_DATE:
                break
            cur = nxt
        if cur > earliest_date:
            effective_dates.append((f"annual renewal of '{earliest_label}' up to {REFERENCE_DATE.isoformat()}", cur))

    preferred_docs: Set[str] = set()
    deprioritized_docs: Set[str] = set()
    rule_notes: List[str] = [
        f"Reference date: {REFERENCE_DATE.isoformat()} (1 December 2026).",
        "Desk Rule 1: Customer is covered by the product edition in use when they bought or last renewed the policy (last 4 UIN digits = filing FY, e.g., 2223 = FY 2022-23).",
        "Desk Rule 2: Where an IRDAI regulation and a policy wording disagree, the IRDAI regulation applies from the policy's first renewal after the regulation took effect (Gazette Regulations 2024 effective 2024-04-01; Master Circular dated 2024-05-29).",
    ]

    # Explicit v1 / v2 mention
    explicit_v1 = bool(re.search(r"\b(v1|version\s*1|edition\s*1)\b", q_low))
    explicit_v2 = bool(re.search(r"\b(v2|version\s*2|edition\s*2)\b", q_low))

    # Group policy docs by product_key
    by_product: dict[str, List[DocMetadata]] = {}
    for meta in docs_meta:
        if meta.doc_type == "policy":
            by_product.setdefault(meta.product_key, []).append(meta)

    for pkey in sorted(matched_product_keys):
        editions = sorted(
            by_product.get(pkey, []),
            key=lambda m: (m.fy_start or date(2000, 1, 1), m.version or 0),
        )
        if len(editions) == 1:
            preferred_docs.add(editions[0].doc_pdf)
            ed = editions[0]
            rule_notes.append(
                f"Matched single-edition product: {ed.insurer} {ed.product_name} ({ed.doc_pdf}, UIN {ed.uin}, filed FY {ed.filing_fy})."
            )
        elif len(editions) > 1:
            ed_desc = ", ".join(
                f"v{m.version} ({m.doc_pdf}, UIN {m.uin}, filed FY {m.filing_fy})" for m in editions
            )
            if explicit_v1 and not explicit_v2:
                for m in editions:
                    (preferred_docs if m.version == 1 else deprioritized_docs).add(m.doc_pdf)
                rule_notes.append(f"Question specifies v1 among editions: {ed_desc}.")
            elif explicit_v2 and not explicit_v1:
                for m in editions:
                    (preferred_docs if m.version == 2 else deprioritized_docs).add(m.doc_pdf)
                rule_notes.append(f"Question specifies v2 among editions: {ed_desc}.")
            elif effective_dates:
                # Use the latest effective date (typically last renewal or projected annual renewal)
                latest_label, latest_date = max(effective_dates, key=lambda x: x[1])
                # Edition in use at latest_date: latest edition whose fy_start <= latest_date
                # Note: if latest_date falls inside a newer edition's filing FY (between fy_start and fy_end),
                # keep both editions visible if uncertain, but mark the likely match as preferred.
                active = [m for m in editions if m.fy_start and m.fy_start <= latest_date]
                if not active:
                    chosen = editions[0]
                    preferred_docs.add(chosen.doc_pdf)
                    for m in editions[1:]:
                        deprioritized_docs.add(m.doc_pdf)
                else:
                    chosen = active[-1]
                    preferred_docs.add(chosen.doc_pdf)
                    # If latest_date is strictly after chosen.fy_end, earlier editions are clearly superseded
                    for m in editions:
                        if m.doc_pdf != chosen.doc_pdf:
                            if chosen.fy_start and latest_date >= chosen.fy_start and (
                                chosen.fy_end is None or latest_date > chosen.fy_end
                            ):
                                deprioritized_docs.add(m.doc_pdf)
                            else:
                                # Inside the filing FY window: keep both accessible in case launch was late in FY
                                preferred_docs.add(m.doc_pdf)
                rule_notes.append(
                    f"Product has multiple editions ({ed_desc}). Date signal '{latest_label}' (~{latest_date.isoformat()}) points to {chosen.doc_pdf} (filed FY {chosen.filing_fy})."
                )
            else:
                for m in editions:
                    preferred_docs.add(m.doc_pdf)
                rule_notes.append(
                    f"Product has multiple editions ({ed_desc}) and no purchase/renewal date was specified; check both editions."
                )

    if len(matched_product_keys) >= 2:
        names = ", ".join(
            f"{by_product[pk][0].insurer} {by_product[pk][0].product_name}"
            for pk in sorted(matched_product_keys)
            if by_product.get(pk)
        )
        rule_notes.append(
            f"Multi-product comparison ({names}): your answer MUST explicitly cover EACH product and include citation_ids for EACH one."
        )

    # 3. Decide whether IRDAI regulatory docs should be boosted/included
    regulatory_keywords = [
        "irdai", "regulation", "circular", "free look", "freelook", "cashless",
        "pre-authorisation", "pre-authorization", "authorization", "authorisation",
        "discharge", "moratorium", "grace period", "waiting period", "pre-existing",
        "ped", "portability", "migrate", "migration", "renewal", "claim settlement",
        "cancel", "cancellation", "ombudsman", "grievance", "cis", "customer information sheet",
        "disclosure", "non-disclosure", "fraud", "proportionate", "deductible", "sub-limit",
    ]
    include_irdai = (
        not matched_product_keys
        or has_temporal_info
        or any(kw in q_low for kw in regulatory_keywords)
    )

    return QueryAnalysis(
        matched_product_keys=matched_product_keys,
        preferred_docs=preferred_docs,
        deprioritized_docs=deprioritized_docs,
        include_irdai=include_irdai,
        has_temporal_info=has_temporal_info,
        rule_context="\n".join(f"- {n}" for n in rule_notes),
    )
