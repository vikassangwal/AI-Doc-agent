"""Offline structured entity, key-value, line-item, and summary extractor."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from docforge.core.schema import BlockType, DocumentResult, EntityExtraction

_VALID_DOC_TYPES = {"invoice", "contract", "research", "resume", "general"}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"\bhttps?://[^\s<>\"')\]]+", re.IGNORECASE)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,5}\)[\s.-]?)?\d{3,5}[\s.-]?\d{3,5}(?:[\s.-]?\d{2,4})?(?!\w)"
)
_DATE_RE = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|"
    r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?,?\s+\d{4})\b",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(
    r"(?:₹|Rs\.?|INR|USD|\$|EUR|€|GBP|£)\s*\d[\d,]*(?:\.\d{1,2})?"
    r"|\b\d[\d,]*(?:\.\d{1,2})?\s*(?:INR|USD|EUR|GBP)\b",
    re.IGNORECASE,
)
_GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_PERCENT_RE = re.compile(r"\b\d+(?:\.\d+)?%")
_INVOICE_NO_RE = re.compile(
    r"\b(?:invoice|inv|bill|receipt)\s*(?:no\.?|number|#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/_-]{2,24})\b"
    r"|\b(?:invoice|bill|receipt)\s*[:#]\s*([A-Z0-9][A-Z0-9/_-]{2,24})\b",
    re.IGNORECASE,
)
_HEADING_MD_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
_KV_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9\s/&().#-]{1,40}):\s+(.+)$")
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9\u0900-\u097F]+")

_DOC_TYPE_KEYWORDS: dict[str, list[str]] = {
    "invoice": [
        "invoice",
        "bill to",
        "subtotal",
        "grand total",
        "gst",
        "gstin",
        "cgst",
        "sgst",
        "igst",
        "tax invoice",
        "due date",
        "payment terms",
        "unit price",
        "qty",
        "amount due",
    ],
    "contract": [
        "agreement",
        "whereas",
        "hereinafter",
        "party",
        "parties",
        "indemnify",
        "indemnification",
        "termination",
        "governing law",
        "jurisdiction",
        "confidential",
        "clause",
        "liability",
        "arbitration",
    ],
    "research": [
        "abstract",
        "introduction",
        "methodology",
        "methods",
        "results",
        "discussion",
        "conclusion",
        "references",
        "bibliography",
        "hypothesis",
        "dataset",
        "et al.",
        "experiment",
    ],
    "resume": [
        "experience",
        "education",
        "skills",
        "summary",
        "objective",
        "certifications",
        "projects",
        "linkedin",
        "github",
        "b.tech",
        "bachelor",
        "master",
        "employment",
    ],
}

_TOTAL_KEY_KEYWORDS = (
    "subtotal",
    "sub total",
    "tax",
    "gst",
    "cgst",
    "sgst",
    "igst",
    "vat",
    "discount",
    "shipping",
    "total",
    "grand total",
    "amount due",
    "balance due",
    "net amount",
)

_STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "from",
    "are",
    "was",
    "were",
    "been",
    "have",
    "has",
    "had",
    "not",
    "but",
    "can",
    "will",
    "shall",
    "may",
    "into",
    "also",
    "more",
    "than",
    "their",
    "about",
    "which",
    "when",
    "where",
    "who",
    "its",
    "our",
    "your",
    "all",
    "any",
    "per",
}


def _dedupe(items: list[str], limit: int = 50) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
        if len(out) >= limit:
            break
    return out


def _detect_doc_type(text: str, doc_type_hint: str) -> tuple[str, int]:
    hint = (doc_type_hint or "auto").strip().lower()
    lower = text.lower()
    scores: dict[str, int] = {}
    for dtype, keywords in _DOC_TYPE_KEYWORDS.items():
        scores[dtype] = sum(1 for kw in keywords if kw in lower)

    if hint in _VALID_DOC_TYPES and hint != "general":
        return hint, scores.get(hint, 0)

    best_type, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score >= 2:
        return best_type, best_score
    return "general", best_score


def _extract_phones(text: str) -> list[str]:
    phones: list[str] = []
    for m in _PHONE_RE.finditer(text):
        candidate = m.group(0).strip()
        digits = re.sub(r"\D", "", candidate)
        if not (7 <= len(digits) <= 15):
            continue
        # Require >=10 digits unless formatted with leading + or area-code parentheses
        if len(digits) < 10 and not (candidate.startswith("+") or "(" in candidate):
            continue
        # Skip plain year ranges like 2020-2024
        if len(digits) == 8 and re.fullmatch(r"(19|20)\d{2}[\s.-](19|20)\d{2}", candidate):
            continue
        phones.append(candidate)
    return _dedupe(phones, limit=25)


def _extract_invoice_numbers(text: str) -> list[str]:
    nums: list[str] = []
    for m in _INVOICE_NO_RE.finditer(text):
        raw = m.group(1) or m.group(2) or ""
        val = raw.strip(".,;: ")
        # Filter out generic words that happen to follow "invoice"
        if val.lower() in {"date", "total", "amount", "to", "for", "from", "bill", "summary"}:
            continue
        if any(ch.isdigit() for ch in val):
            nums.append(val)
    return _dedupe(nums, limit=15)


def _extract_headings(doc: DocumentResult) -> list[str]:
    headings: list[str] = []
    for block in doc.blocks:
        if block.type in (BlockType.TITLE, BlockType.HEADING) and block.text:
            headings.append(block.text.lstrip("#").strip())
    if not headings and doc.markdown:
        headings.extend(m.group(1).strip() for m in _HEADING_MD_RE.finditer(doc.markdown))
    return _dedupe(headings, limit=30)


def _extract_key_values(doc: DocumentResult, text: str) -> dict[str, Any]:
    kvs: dict[str, Any] = {}

    def add_kv(raw_key: str, raw_val: str) -> None:
        key = raw_key.strip().strip("*_# ")
        val = raw_val.strip().strip("*_ ")
        if not key or not val:
            return
        if len(key) > 42 or len(val) > 200:
            return
        if key.lower().startswith(("http", "www")):
            return
        if key not in kvs:
            kvs[key] = val

    for block in doc.blocks:
        if block.type == BlockType.KEY_VALUE and ":" in block.text:
            k, v = block.text.split(":", 1)
            add_kv(k, v)

    for line in text.splitlines():
        stripped = line.strip().lstrip("-*• ")
        if not stripped or stripped.startswith("|") or stripped.startswith("#"):
            continue
        m = _KV_LINE_RE.match(stripped)
        if m:
            add_kv(m.group(1), m.group(2))
            if len(kvs) >= 40:
                break

    # Extract table-based invoice totals
    for table in doc.tables:
        for row in table.rows:
            if len(row) < 2:
                continue
            label = str(row[0]).strip()
            last_val = str(row[-1]).strip()
            if not label or not last_val:
                continue
            label_lower = label.lower()
            if any(kw in label_lower for kw in _TOTAL_KEY_KEYWORDS) and _NUMBER_RE.search(last_val):
                add_kv(label, last_val)

    return kvs


def _extract_line_items(doc: DocumentResult) -> list[dict[str, Any]]:
    for table in doc.tables:
        headers = [str(h).strip() for h in table.headers if str(h).strip()]
        if len(headers) < 2 or not table.rows:
            continue

        numeric_cells = 0
        total_cells = 0
        for row in table.rows:
            for cell in row[1:]:
                total_cells += 1
                if _NUMBER_RE.search(str(cell)):
                    numeric_cells += 1

        if total_cells == 0 or numeric_cells == 0:
            continue

        items: list[dict[str, Any]] = []
        for row in table.rows[:50]:
            label = str(row[0]).strip().lower() if row else ""
            if any(label.startswith(kw) for kw in ("subtotal", "sub total", "total", "grand total", "tax", "gst")):
                continue
            record: dict[str, Any] = {}
            for idx, header in enumerate(headers):
                record[header] = str(row[idx]).strip() if idx < len(row) else ""
            if any(v for v in record.values()):
                items.append(record)

        if items:
            return items

    return []


def _build_extractive_summary(text: str, max_sentences: int = 3) -> str:
    # Clean markdown noise before sentence segmentation
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("|") or re.fullmatch(r"[-=*_]{3,}", s):
            continue
        cleaned_lines.append(re.sub(r"^#{1,6}\s+", "", s))

    joined = " ".join(cleaned_lines)
    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(joined) if len(s.strip()) >= 25]
    if not raw_sentences:
        snippet = joined[:280].strip()
        return snippet

    if len(raw_sentences) <= max_sentences:
        return " ".join(raw_sentences)

    freq: Counter[str] = Counter()
    for sent in raw_sentences:
        for w in _WORD_RE.findall(sent.lower()):
            if len(w) >= 3 and w not in _STOPWORDS:
                freq[w] += 1

    scored: list[tuple[float, int, str]] = []
    for idx, sent in enumerate(raw_sentences):
        words = [w for w in _WORD_RE.findall(sent.lower()) if len(w) >= 3 and w not in _STOPWORDS]
        if not words:
            continue
        score = sum(freq[w] for w in words) / max(len(words), 1)
        if idx < 3:
            score *= 1.2
        if _AMOUNT_RE.search(sent) or _DATE_RE.search(sent):
            score *= 1.15
        scored.append((score, idx, sent))

    top = sorted(scored, key=lambda t: t[0], reverse=True)[:max_sentences]
    top_ordered = sorted(top, key=lambda t: t[1])
    return " ".join(t[2] for t in top_ordered)


def extract_entities(doc: DocumentResult, doc_type_hint: str = "auto") -> EntityExtraction:
    """Extract structured entities, key-value pairs, line items, and summary offline."""
    text = (doc.plain_text or doc.markdown or "").strip()
    warnings: list[str] = []

    if not text:
        return EntityExtraction(
            doc_type_detected=doc_type_hint if doc_type_hint in _VALID_DOC_TYPES else "general",
            summary="",
            key_values={},
            entities={},
            line_items=[],
            confidence=0.0,
            warnings=["Document contains no extractable text."],
        )

    doc_type, keyword_hits = _detect_doc_type(text, doc_type_hint)

    emails = _dedupe(_EMAIL_RE.findall(text))
    urls = _dedupe([u.rstrip(".,;:)") for u in _URL_RE.findall(text)])
    phone_numbers = _extract_phones(text)
    dates = _dedupe(_DATE_RE.findall(text))
    amounts = _dedupe(_AMOUNT_RE.findall(text))
    gst_numbers = _dedupe(_GSTIN_RE.findall(text.upper()))
    pan_numbers = _dedupe(_PAN_RE.findall(text.upper()))
    percentages = _dedupe(_PERCENT_RE.findall(text))
    invoice_numbers = _extract_invoice_numbers(text)
    headings = _extract_headings(doc)

    entities: dict[str, list[str]] = {
        "emails": emails,
        "urls": urls,
        "phone_numbers": phone_numbers,
        "dates": dates,
        "amounts": amounts,
        "gst_numbers": gst_numbers,
        "pan_numbers": pan_numbers,
        "percentages": percentages,
        "invoice_numbers": invoice_numbers,
        "headings": headings,
    }

    key_values = _extract_key_values(doc, text)
    line_items = _extract_line_items(doc)
    summary = _build_extractive_summary(text)

    non_empty_entity_types = sum(1 for v in entities.values() if v)
    confidence = 0.25
    if len(text) >= 100:
        confidence += 0.15
    if doc_type != "general" or keyword_hits >= 2:
        confidence += 0.15
    confidence += min(0.25, non_empty_entity_types * 0.04)
    if key_values:
        confidence += min(0.1, len(key_values) * 0.02)
    if line_items:
        confidence += 0.1
    confidence = round(min(1.0, max(0.0, confidence)), 2)

    return EntityExtraction(
        doc_type_detected=doc_type,
        summary=summary,
        key_values=key_values,
        entities=entities,
        line_items=line_items,
        confidence=confidence,
        warnings=warnings,
    )
