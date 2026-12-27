"""Document comparison utility with similarity metrics and side-by-side diff hunks."""

from __future__ import annotations

import difflib
from typing import Any

from docforge.core.schema import DocumentResult


def compare_documents(doc_a: DocumentResult, doc_b: DocumentResult) -> dict[str, Any]:
    """Compare two DocumentResult objects and return metrics plus structured diff hunks."""
    text_a = doc_a.markdown or doc_a.plain_text or ""
    text_b = doc_b.markdown or doc_b.plain_text or ""

    lines_a = text_a.splitlines()
    lines_b = text_b.splitlines()

    matcher = difflib.SequenceMatcher(None, lines_a, lines_b)
    similarity_ratio = round(matcher.ratio(), 4)

    added_lines = 0
    removed_lines = 0
    unchanged_lines = 0
    hunks: list[dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        a_slice = lines_a[i1:i2]
        b_slice = lines_b[j1:j2]

        if tag == "equal":
            unchanged_lines += len(a_slice)
        elif tag == "insert":
            added_lines += len(b_slice)
        elif tag == "delete":
            removed_lines += len(a_slice)
        elif tag == "replace":
            removed_lines += len(a_slice)
            added_lines += len(b_slice)

        hunks.append(
            {
                "tag": tag,
                "a_start": i1,
                "a_end": i2,
                "b_start": j1,
                "b_end": j2,
                "a_lines": a_slice,
                "b_lines": b_slice,
            }
        )

    words_a = len(text_a.split())
    words_b = len(text_b.split())
    tables_a = len(doc_a.tables)
    tables_b = len(doc_b.tables)

    return {
        "doc_a_id": doc_a.doc_id,
        "doc_b_id": doc_b.doc_id,
        "doc_a_name": doc_a.metadata.filename,
        "doc_b_name": doc_b.metadata.filename,
        "similarity_ratio": similarity_ratio,
        "lines": {
            "added": added_lines,
            "removed": removed_lines,
            "unchanged": unchanged_lines,
            "total_a": len(lines_a),
            "total_b": len(lines_b),
        },
        "words": {
            "doc_a": words_a,
            "doc_b": words_b,
            "delta": words_b - words_a,
        },
        "chars": {
            "doc_a": len(text_a),
            "doc_b": len(text_b),
            "delta": len(text_b) - len(text_a),
        },
        "tables": {
            "doc_a": tables_a,
            "doc_b": tables_b,
            "delta": tables_b - tables_a,
        },
        "hunks": hunks,
    }
