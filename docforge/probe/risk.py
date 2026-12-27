"""Domain-specific risk and verification checks for DocForge AI Probe."""

from __future__ import annotations

import re
from typing import Any

from docforge.core.schema import DocumentResult, EntityExtraction

_NUMBER_RE = re.compile(r"(?:₹|\$|€|£|Rs\.?|INR|USD)?\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)")

_CONTRACT_CLAUSES: dict[str, tuple[str, re.Pattern[str]]] = {
    "confidentiality": (
        "medium",
        re.compile(r"\b(?:confidential(?:ity)?|non[\s\-]?disclosure|nda|proprietary information)\b", re.IGNORECASE),
    ),
    "liability": (
        "high",
        re.compile(r"\b(?:limitation of liability|liability|indemnif(?:y|ication)|consequential damages)\b", re.IGNORECASE),
    ),
    "termination": (
        "high",
        re.compile(r"\b(?:terminat(?:e|ion)|notice period|for convenience|for cause)\b", re.IGNORECASE),
    ),
    "sla": (
        "low",
        re.compile(r"\b(?:sla|service level(?: agreement)?|uptime|availability|response time)\b", re.IGNORECASE),
    ),
    "governing_law": (
        "medium",
        re.compile(r"\b(?:governing law|jurisdiction|arbitration|applicable law|courts of)\b", re.IGNORECASE),
    ),
    "data_protection": (
        "high",
        re.compile(r"\b(?:data protection|dpdp|gdpr|personal data|privacy|data breach|data principal)\b", re.IGNORECASE),
    ),
    "payment_terms": (
        "medium",
        re.compile(r"\b(?:payment terms?|net\s*\d+|invoice due|billing cycle|consideration|fees? payable)\b", re.IGNORECASE),
    ),
}

_GSTIN_RE = re.compile(r"(?<![A-Z0-9])\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z](?![A-Z0-9])")
_INVOICE_NO_RE = re.compile(r"\b(?:invoice|inv|bill)\s*(?:no\.?|number|#|:)\s*[:#\-]?\s*([A-Z0-9\-/]{3,})", re.IGNORECASE)
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}"
    r"|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[\s,]+\d{2,4})\b",
    re.IGNORECASE,
)


def _parse_amount(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    m = _NUMBER_RE.search(text)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _detect_doc_type(text: str, entities: EntityExtraction | None) -> str:
    if entities and entities.doc_type_detected:
        detected = entities.doc_type_detected.strip().lower()
        if detected and detected not in ("auto", "general", "unknown"):
            return detected

    low = text.lower()
    if any(k in low for k in ("tax invoice", "invoice no", "subtotal", "grand total", "cgst", "sgst", "igst")):
        return "invoice"
    if any(k in low for k in ("governing law", "limitation of liability", "termination", "confidentiality", "agreement")):
        return "contract"
    if any(k in low for k in ("abstract", "references", "bibliography", "methodology", "et al.")):
        return "research"
    return "general"


def _extract_invoice_amounts(
    text: str, kv: dict[str, Any]
) -> tuple[float | None, float | None, float | None]:
    subtotal: float | None = None
    tax_parts: list[float] = []
    explicit_total_tax: float | None = None
    grand_total: float | None = None

    for k, v in kv.items():
        kl = str(k).strip().lower()
        amt = _parse_amount(v)
        if amt is None:
            continue
        if subtotal is None and ("sub total" in kl or "subtotal" in kl or "taxable" in kl):
            subtotal = amt
        elif grand_total is None and ("grand total" in kl or "total amount" in kl or "amount due" in kl or kl == "total"):
            grand_total = amt
        elif any(t in kl for t in ("cgst", "sgst", "igst")):
            tax_parts.append(amt)
        elif any(t in kl for t in ("total tax", "tax", "vat", "gst")) and "gstin" not in kl:
            if explicit_total_tax is None:
                explicit_total_tax = amt

    if subtotal is None:
        m = re.search(
            r"(?im)\b(?:sub[\s\-]?total|taxable\s+(?:value|amount))\s*[:=\-]?\s*"
            r"(?:₹|\$|€|£|Rs\.?|INR|USD)?\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)",
            text,
        )
        if m:
            subtotal = float(m.group(1).replace(",", ""))

    if grand_total is None:
        m = re.search(
            r"(?im)\b(?:grand\s+total|total\s+amount(?:\s+due)?|amount\s+payable|net\s+payable|total\s+due)\s*[:=\-]?\s*"
            r"(?:₹|\$|€|£|Rs\.?|INR|USD)?\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)",
            text,
        )
        if m:
            grand_total = float(m.group(1).replace(",", ""))

    if not tax_parts:
        for label in ("cgst", "sgst", "igst"):
            m = re.search(
                rf"(?im)\b{label}(?:\s*@\s*\d+(?:\.\d+)?%?)?\s*[:=\-]?\s*"
                r"(?:₹|\$|€|£|Rs\.?|INR|USD)?\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)",
                text,
            )
            if m:
                tax_parts.append(float(m.group(1).replace(",", "")))

    if explicit_total_tax is None and not tax_parts:
        m = re.search(
            r"(?im)\b(?:total\s+tax|vat|gst|tax)(?!\s*(?:invoice|id|no|number|in))"
            r"(?:\s*@\s*\d+(?:\.\d+)?%?)?\s*[:=\-]?\s*"
            r"(?:₹|\$|€|£|Rs\.?|INR|USD)?\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)",
            text,
        )
        if m:
            explicit_total_tax = float(m.group(1).replace(",", ""))

    tax: float | None = None
    if explicit_total_tax is not None:
        tax = explicit_total_tax
    elif tax_parts:
        tax = round(sum(tax_parts), 2)

    return subtotal, tax, grand_total


def _check_invoice(
    text: str, entities: EntityExtraction | None
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    kv = entities.key_values if entities else {}
    ent_map = entities.entities if entities else {}
    flags: list[dict[str, str]] = []

    subtotal, tax, grand_total = _extract_invoice_amounts(text, kv)
    math_check: dict[str, Any] = {
        "subtotal": subtotal,
        "tax": tax,
        "grand_total": grand_total,
        "expected_total": None,
        "discrepancy": None,
        "math_verified": None,
    }

    if subtotal is not None and grand_total is not None:
        effective_tax = tax if tax is not None else 0.0
        expected = round(subtotal + effective_tax, 2)
        discrepancy = round(grand_total - expected, 2)
        verified = abs(discrepancy) <= 2.0
        math_check["expected_total"] = expected
        math_check["discrepancy"] = discrepancy
        math_check["math_verified"] = verified
        if not verified:
            flags.append(
                {
                    "severity": "high",
                    "code": "INVOICE_MATH_MISMATCH",
                    "message": (
                        f"Invoice math mismatch: subtotal ({subtotal:.2f}) + tax ({effective_tax:.2f}) "
                        f"= {expected:.2f}, but grand total is {grand_total:.2f} "
                        f"(discrepancy: {discrepancy:+.2f})."
                    ),
                }
            )
    else:
        flags.append(
            {
                "severity": "medium",
                "code": "INVOICE_TOTALS_INCOMPLETE",
                "message": "Could not extract both subtotal and grand total to verify invoice math.",
            }
        )

    has_gstin = bool(
        _GSTIN_RE.search(text)
        or any("gstin" in str(k).lower() and v for k, v in kv.items())
        or ent_map.get("gstin")
    )
    if not has_gstin:
        flags.append(
            {
                "severity": "medium",
                "code": "MISSING_GSTIN",
                "message": "No GSTIN found on invoice.",
            }
        )

    has_date = bool(
        _DATE_RE.search(text)
        or any("date" in str(k).lower() and v for k, v in kv.items())
        or ent_map.get("dates")
    )
    if not has_date:
        flags.append(
            {
                "severity": "medium",
                "code": "MISSING_INVOICE_DATE",
                "message": "No invoice date detected.",
            }
        )

    has_inv_no = bool(
        _INVOICE_NO_RE.search(text)
        or any(
            ("invoice" in str(k).lower() and ("no" in str(k).lower() or "num" in str(k).lower()))
            and v
            for k, v in kv.items()
        )
    )
    if not has_inv_no:
        flags.append(
            {
                "severity": "medium",
                "code": "MISSING_INVOICE_NUMBER",
                "message": "No invoice number detected.",
            }
        )

    return math_check, flags


def _check_contract(text: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    present: list[str] = []
    missing: list[str] = []
    flags: list[dict[str, str]] = []

    for clause, (severity, pattern) in _CONTRACT_CLAUSES.items():
        if pattern.search(text):
            present.append(clause)
        else:
            missing.append(clause)
            flags.append(
                {
                    "severity": severity,
                    "code": f"MISSING_CLAUSE_{clause.upper()}",
                    "message": f"Contract appears to be missing a '{clause}' clause.",
                }
            )

    coverage_pct = round(len(present) * 100.0 / len(_CONTRACT_CLAUSES), 1)
    clause_check = {
        "present_clauses": present,
        "missing_clauses": missing,
        "coverage_pct": coverage_pct,
    }
    return clause_check, flags


def _check_research(doc: DocumentResult, text: str) -> list[dict[str, str]]:
    flags: list[dict[str, str]] = []

    has_formulas = bool(doc.formulas) or bool(re.search(r"\$\$.+?\$\$|\\\[.+?\\\]", text, re.DOTALL))
    if not has_formulas:
        flags.append(
            {
                "severity": "low",
                "code": "NO_FORMULAS_DETECTED",
                "message": "No mathematical formulas were extracted from this research document.",
            }
        )

    if not doc.tables:
        flags.append(
            {
                "severity": "low",
                "code": "NO_TABLES_DETECTED",
                "message": "No tables were extracted from this research document.",
            }
        )

    has_citations = bool(
        re.search(r"(?im)^(?:#+\s*)?(?:references|bibliography)\b", text)
        or re.search(r"\[\d+\]", text)
        or re.search(r"\bet\s+al\.", text, re.IGNORECASE)
    )
    if not has_citations:
        flags.append(
            {
                "severity": "medium",
                "code": "MISSING_CITATIONS",
                "message": "No citations or references section detected.",
            }
        )

    return flags


def probe_risks(
    doc: DocumentResult, entities: EntityExtraction | None = None
) -> dict[str, Any]:
    """Run domain-specific compliance and mathematical verification checks."""
    text = doc.plain_text or doc.markdown or ""
    doc_type = _detect_doc_type(text, entities)

    math_check: dict[str, Any] | None = None
    clause_check: dict[str, Any] | None = None
    flags: list[dict[str, str]] = []

    if doc_type == "invoice":
        math_check, flags = _check_invoice(text, entities)
    elif doc_type == "contract":
        clause_check, flags = _check_contract(text)
    elif doc_type == "research":
        flags = _check_research(doc, text)

    severities = {f["severity"] for f in flags}
    if "high" in severities:
        risk_level = "high"
    elif "medium" in severities:
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        "doc_type": doc_type,
        "risk_level": risk_level,
        "math_check": math_check,
        "clause_check": clause_check,
        "flags": flags,
    }
