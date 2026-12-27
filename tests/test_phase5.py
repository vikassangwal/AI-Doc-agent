"""Phase 5 tests: optional API key auth middleware & image upload graceful handling."""

from __future__ import annotations

import os

from fastapi.testclient import TestClient

from docforge.api.server import app

client = TestClient(app)


def test_optional_api_key_auth(monkeypatch):
    # Open by default
    assert client.get("/api/engines").status_code == 200

    # Protected when DOCFORGE_API_KEY is set
    monkeypatch.setenv("DOCFORGE_API_KEY", "secret-test-key")
    assert client.get("/api/health").status_code == 200  # health stays open
    assert client.get("/api/engines").status_code == 401
    assert client.get("/api/engines", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/engines", headers={"X-API-Key": "secret-test-key"}).status_code == 200


def test_image_upload_graceful():
    # Minimal 1x1 PNG bytes — should not crash even without optional OCR installed
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    resp = client.post(
        "/api/process",
        files={"file": ("scan.png", png_bytes, "image/png")},
        data={"options_json": '{"engine":"auto"}'},
    )
    assert resp.status_code == 200
    assert resp.json()["document"]["metadata"]["filename"] == "scan.png"
    assert client.delete("/api/history").status_code == 200
