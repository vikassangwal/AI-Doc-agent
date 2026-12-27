"""Document extraction quality analysis for DocForge AI Probe."""

from __future__ import annotations

import re
from typing import Any

from docforge.core.schema import BlockType, DocumentResult


def _compute_language_breakdown(text: str) -> dict[str, float]:
    latin = 0
    devanagari = 0
    digits_symbols = 0
    other = 0
    total = 0

    for ch in text:
        if ch.isspace():
            continue
        total += 1
        code = ord(ch)
        if (65 <= code <= 90) or (97 <= code <= 122) or (0x00C0 <= code <= 0x024F):
            latin += 1
        elif 0x0900 <= code <= 0x097F:
            devanagari += 1
        elif ch.isdigit() or not ch.isalpha():
            digits_symbols += 1
        else:
            other += 1

    if total == 0:
        return {
            "latin_pct": 0.0,
            "devanagari_pct": 0.0,
            "digits_symbols_pct": 0.0,
            "other_pct": 0.0,
        }

    return {
        "latin_pct": round(latin * 100.0 / total, 2),
        "devanagari_pct": round(devanagari * 100.0 / total, 2),
        "digits_symbols_pct": round(digits_symbols * 100.0 / total, 2),
        "other_pct": round(other * 100.0 / total, 2),
    }


def _compute_duplicate_line_ratio(text: str) -> float:
    lines = [re.sub(r"\s+", " ", line.strip().lower()) for line in text.splitlines()]
    non_empty = [line for line in lines if line]
    if len(non_empty) < 2:
        return 0.0
    unique_count = len(set(non_empty))
    return round(1.0 - (unique_count / len(non_empty)), 4)


def probe_quality(doc: DocumentResult) -> dict[str, Any]:
    """Evaluate extraction completeness, structure, and text quality."""
    text = doc.plain_text or doc.markdown or ""
    word_count = len(text.split()) if text.strip() else doc.metadata.word_count
    block_count = len(doc.blocks)
    table_count = len(doc.tables)
    formula_count = len(doc.formulas)

    heading_count = sum(
        1 for b in doc.blocks if b.type in (BlockType.TITLE, BlockType.HEADING)
    )
    if heading_count == 0 and doc.markdown:
        heading_count = len(re.findall(r"(?m)^#{1,6}\s+\S", doc.markdown))

    duplicate_line_ratio = _compute_duplicate_line_ratio(text)
    language_breakdown = _compute_language_breakdown(text)

    empty_blocks = sum(
        1
        for b in doc.blocks
        if b.type not in (BlockType.PAGE_BREAK, BlockType.IMAGE)
        and not (b.text or "").strip()
    )

    broken_tables = 0
    for table in doc.tables:
        if not table.headers and not table.rows:
            broken_tables += 1
        elif table.headers:
            expected_cols = len(table.headers)
            if any(len(row) != expected_cols for row in table.rows):
                broken_tables += 1

    issues: list[str] = []
    recommendations: list[str] = []
    score = 100.0

    if word_count == 0:
        score = 0.0
        issues.append("No text content extracted from document.")
        recommendations.append("Enable OCR or retry with a layout-aware engine.")
    elif word_count < 30:
        score -= 25.0
        issues.append(f"Very low word count ({word_count} words).")
        recommendations.append("Verify the file is not scanned or image-only; enable OCR.")
    elif word_count < 100:
        score -= 10.0
        issues.append(f"Low word count ({word_count} words).")

    if word_count >= 250 and heading_count == 0:
        score -= 10.0
        issues.append("No structural headings detected in a multi-paragraph document.")
        recommendations.append("Use Docling or Marker to preserve heading hierarchy.")

    if duplicate_line_ratio > 0.35:
        score -= 20.0
        issues.append(
            f"High duplicate line ratio ({duplicate_line_ratio:.0%}), possible OCR or header/footer repetition."
        )
        recommendations.append("Deduplicate repeated headers/footers before chunking.")
    elif duplicate_line_ratio > 0.15:
        score -= 8.0
        issues.append(
            f"Moderate duplicate line ratio ({duplicate_line_ratio:.0%})."
        )

    if block_count > 0 and empty_blocks > 0:
        empty_ratio = empty_blocks / block_count
        if empty_ratio > 0.2:
            score -= 15.0
            issues.append(f"{empty_blocks} of {block_count} blocks are empty.")
            recommendations.append("Filter empty blocks prior to indexing.")
        elif empty_blocks >= 2:
            score -= 5.0
            issues.append(f"Detected {empty_blocks} empty blocks.")

    if broken_tables > 0:
        score -= min(20.0, broken_tables * 7.0)
        issues.append(f"{broken_tables} table(s) have empty structure or mismatched column counts.")
        recommendations.append("Review table extraction or switch to a table-aware engine.")

    if doc.warnings:
        score -= min(10.0, len(doc.warnings) * 2.5)
        issues.append(f"Engine reported {len(doc.warnings)} processing warning(s).")

    if language_breakdown["digits_symbols_pct"] > 55.0 and word_count > 20:
        score -= 10.0
        issues.append("More than 55% of characters are digits or symbols.")
        recommendations.append("Inspect for garbled OCR output or encoding issues.")

    quality_score = int(round(max(0.0, min(100.0, score))))
    if quality_score >= 85:
        grade = "A"
    elif quality_score >= 70:
        grade = "B"
    elif quality_score >= 50:
        grade = "C"
    else:
        grade = "D"

    return {
        "quality_score": quality_score,
        "grade": grade,
        "word_count": word_count,
        "block_count": block_count,
        "table_count": table_count,
        "formula_count": formula_count,
        "heading_count": heading_count,
        "duplicate_line_ratio": duplicate_line_ratio,
        "language_breakdown": language_breakdown,
        "issues": issues,
        "recommendations": recommendations,
    }
