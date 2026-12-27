"""Phase 3 tests: HITL Review persistence, Probe Audit HTML report & PII-Redacted export."""

from __future__ import annotations

from fastapi.testclient import TestClient

from docforge.api.server import app

client = TestClient(app)


def test_hitl_review_and_audit_exports():
    res = client.post("/api/samples/sample_invoice_in.txt/process", json={"engine": "auto"})
    assert res.status_code == 200
    doc_id = res.json()["document"]["doc_id"]

    # Save HITL review
    save = client.post(
        f"/api/review/{doc_id}",
        json={
            "approved": True,
            "fields": [{"key": "grand_total", "value": "401200", "status": "verified"}],
            "reviewer_note": "GSTIN and totals checked manually.",
        },
    )
    assert save.status_code == 200
    assert save.json()["approved"] is True

    # Reload HITL review
    loaded = client.get(f"/api/review/{doc_id}")
    assert loaded.status_code == 200
    assert loaded.json()["reviewer_note"] == "GSTIN and totals checked manually."

    # Probe Audit HTML report export
    audit = client.get(f"/api/export/{doc_id}/probe-html")
    assert audit.status_code == 200
    assert "Probe Audit Report" in audit.text
    assert "sample_invoice_in.txt" in audit.text

    # PII Redacted export
    redacted = client.get(f"/api/export/{doc_id}/redacted")
    assert redacted.status_code == 200
    assert "REDACTED_" in redacted.text

    # Clean up
    assert client.delete("/api/history").status_code == 200
