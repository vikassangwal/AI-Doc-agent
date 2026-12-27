"""Unified AI Document Probe report runner."""

from __future__ import annotations

from typing import Any

from docforge.core.schema import DocumentResult, EntityExtraction
from docforge.probe.pii import probe_pii
from docforge.probe.quality import probe_quality
from docforge.probe.risk import probe_risks


def _risk_to_score(risk_level: str) -> float:
    return {"low": 100.0, "medium": 70.0, "high": 40.0}.get(risk_level, 70.0)


def run_full_probe(
    doc: DocumentResult, entities: EntityExtraction | None = None
) -> dict[str, Any]:
    """Run PII, extraction quality, and domain risk probes and return a unified report."""
    pii_report = probe_pii(doc)
    quality_report = probe_quality(doc)
    risk_report = probe_risks(doc, entities=entities)

    quality_score = float(quality_report["quality_score"])
    pii_score = max(
        0.0, _risk_to_score(pii_report["risk_level"]) - min(20.0, pii_report["total_findings"] * 2.0)
    )
    risk_score = _risk_to_score(risk_report["risk_level"])
    high_flags = sum(1 for f in risk_report["flags"] if f["severity"] == "high")
    med_flags = sum(1 for f in risk_report["flags"] if f["severity"] == "medium")
    risk_score = max(0.0, risk_score - min(20.0, high_flags * 5.0 + med_flags * 2.0))

    overall_score = int(
        round(
            max(
                0.0,
                min(100.0, 0.45 * quality_score + 0.25 * pii_score + 0.30 * risk_score),
            )
        )
    )

    summary = (
        f"Overall Probe Score: {overall_score}/100. "
        f"Extraction quality is Grade {quality_report['grade']} ({quality_report['quality_score']}/100, "
        f"{quality_report['word_count']} words). "
        f"PII risk is {pii_report['risk_level']} ({pii_report['total_findings']} finding(s)). "
        f"Document type '{risk_report['doc_type']}' has {risk_report['risk_level']} domain risk "
        f"with {len(risk_report['flags'])} flag(s)."
    )

    return {
        "overall_score": overall_score,
        "summary": summary,
        "pii": pii_report,
        "quality": quality_report,
        "risks": risk_report,
    }
