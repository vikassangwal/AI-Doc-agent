"""PII and sensitive data detection for DocForge AI Probe."""

from __future__ import annotations

import re
from typing import Any

from docforge.core.schema import DocumentResult

# Ordered from most specific / highest priority to least specific so overlapping
# spans (e.g. a PAN embedded inside a GSTIN, or a phone inside a credit card)
# are claimed once by the right detector.
_PII_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "api_key",
        "high",
        re.compile(
            r"\b(?:sk-proj-[A-Za-z0-9_\-]{20,}|sk-[A-Za-z0-9_\-]{20,}"
            r"|AIza[0-9A-Za-z_\-]{30,}|ghp_[A-Za-z0-9]{20,}"
            r"|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16})\b"
        ),
    ),
    (
        "gstin",
        "low",
        re.compile(
            r"(?<![A-Z0-9])\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z](?![A-Z0-9])"
        ),
    ),
    (
        "credit_card_like",
        "high",
        re.compile(r"(?<!\d)(?:\d{4}[\s\-]?){3}\d{4}(?!\d)"),
    ),
    (
        "pan",
        "high",
        re.compile(r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])"),
    ),
    (
        "aadhaar_like",
        "high",
        re.compile(
            r"(?<![\d+\-])(?:[2-9]\d{3}[\s\-]\d{4}[\s\-]\d{4}|[2-9]\d{11})(?![\d\-])"
        ),
    ),
    (
        "email",
        "medium",
        re.compile(
            r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])"
        ),
    ),
    (
        "upi_id",
        "medium",
        re.compile(
            r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._\-]{2,64}@"
            r"(?:ok(?:axis|hdfcbank|icici|sbi|bizaxis)|ybl|ibl|axl|paytm|apl|upi"
            r"|fbl|icici|hdfc(?:bank)?|sbi|kotak|barodampay|pnb|indus|rbl"
            r"|yes(?:bank)?|federal|idfc(?:bank)?|unionbank|boi|citi|hsbc|sc"
            r"|airtel|jio|postbank|jupiteraxis|slice|cred|naviaxis"
            r"|wa(?:icici|hdfcbank|sbi|axis)|freecharge|mobikwik"
            r"|pt(?:sbi|yes|axis|hdfc)|axis(?:bank)?|bob|canara|sib|cub|kvb"
            r"|indianbank|bandhan|aubank|bank)(?![A-Za-z0-9.])",
            re.IGNORECASE,
        ),
    ),
    (
        "phone",
        "medium",
        re.compile(
            r"(?<!\d)(?:\+91[\s\-]?[6-9]\d{4}[\s\-]?\d{5}"
            r"|\+\d{1,3}[\s\-]?\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{4}"
            r"|(?<!\+)(?:0)?[6-9]\d{4}[\s\-]?\d{5})(?!\d)"
        ),
    ),
]


def _overlaps(span: tuple[int, int], claimed: list[tuple[int, int]]) -> bool:
    s0, s1 = span
    for c0, c1 in claimed:
        if s0 < c1 and c0 < s1:
            return True
    return False


def _mask_value(value: str, pii_type: str) -> str:
    cleaned = value.strip()
    n = len(cleaned)
    if pii_type == "email" and "@" in cleaned:
        local, domain = cleaned.split("@", 1)
        masked_local = (local[0] + "***") if len(local) > 1 else "*"
        return f"{masked_local}@{domain}"
    if pii_type == "upi_id" and "@" in cleaned:
        local, handle = cleaned.split("@", 1)
        masked_local = (local[0] + "***") if len(local) > 1 else "*"
        return f"{masked_local}@{handle}"
    if n <= 4:
        return "*" * n
    if n <= 8:
        return cleaned[:1] + "*" * (n - 2) + cleaned[-1:]
    return cleaned[:2] + "*" * (n - 6) + cleaned[-4:]


def _build_context(text: str, start: int, end: int, masked: str, window: int = 30) -> str:
    ctx_start = max(0, start - window)
    ctx_end = min(len(text), end + window)
    prefix = text[ctx_start:start].replace("\n", " ")
    suffix = text[end:ctx_end].replace("\n", " ")
    lead = "..." if ctx_start > 0 else ""
    trail = "..." if ctx_end < len(text) else ""
    return f"{lead}{prefix}{masked}{suffix}{trail}".strip()


def probe_pii(doc: DocumentResult) -> dict[str, Any]:
    """Scan a DocumentResult for PII and sensitive tokens."""
    text = doc.plain_text or doc.markdown or ""
    matches: list[dict[str, Any]] = []
    claimed_spans: list[tuple[int, int]] = []

    for pii_type, severity, pattern in _PII_PATTERNS:
        for m in pattern.finditer(text):
            span = m.span()
            if _overlaps(span, claimed_spans):
                continue
            raw_val = m.group(0)
            # Avoid false-positive credit card matches on pure dates/zeros
            if pii_type == "credit_card_like":
                digits_only = re.sub(r"\D", "", raw_val)
                if len(digits_only) != 16 or len(set(digits_only)) == 1:
                    continue
            # Avoid matching 12-digit numbers that are actually repeating fillers
            if pii_type == "aadhaar_like":
                digits_only = re.sub(r"\D", "", raw_val)
                if len(digits_only) != 12 or len(set(digits_only)) == 1:
                    continue

            claimed_spans.append(span)
            masked = _mask_value(raw_val, pii_type)
            matches.append(
                {
                    "start": span[0],
                    "end": span[1],
                    "type": pii_type,
                    "severity": severity,
                    "masked_value": masked,
                    "sample_context": _build_context(text, span[0], span[1], masked),
                }
            )

    matches.sort(key=lambda item: item["start"])

    counts_by_type: dict[str, int] = {}
    findings: list[dict[str, str]] = []
    has_high = False
    has_medium = False

    for item in matches:
        t = item["type"]
        sev = item["severity"]
        counts_by_type[t] = counts_by_type.get(t, 0) + 1
        if sev == "high":
            has_high = True
        elif sev == "medium":
            has_medium = True
        findings.append(
            {
                "type": t,
                "severity": sev,
                "masked_value": item["masked_value"],
                "sample_context": item["sample_context"],
            }
        )

    # Build redacted preview from the full text before slicing so matches
    # straddling index 1500 cannot leak partial sensitive values.
    parts: list[str] = []
    cursor = 0
    for item in matches:
        parts.append(text[cursor : item["start"]])
        parts.append(f"[REDACTED_{item['type'].upper()}]")
        cursor = item["end"]
    parts.append(text[cursor:])
    redacted_preview = "".join(parts)[:1500]

    total = len(findings)
    if has_high or total >= 5:
        risk_level = "high"
    elif has_medium:
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        "total_findings": total,
        "risk_level": risk_level,
        "counts_by_type": counts_by_type,
        "findings": findings,
        "redacted_preview": redacted_preview,
    }
