"""Phase 4 tests: SQLite document persistence, pluggable LLM providers, and /workspace route."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from docforge.api.server import app
from docforge.core.schema import ProcessingOptions
from docforge.core.store import SQLiteDocumentStore
from docforge.engines import engine_router
from docforge.pipeline import chunk_document, extract_entities
from docforge.probe import run_full_probe

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
client = TestClient(app)


def test_sqlite_doc_store_roundtrip(tmp_path: Path):
    db = tmp_path / "docs.db"
    store = SQLiteDocumentStore(db_path=db)
    doc = engine_router.process(SAMPLES_DIR / "sample_invoice_in.txt", ProcessingOptions(), "sample_invoice_in.txt")
    chunks = chunk_document(doc)
    entities = extract_entities(doc)
    probe = run_full_probe(doc, entities)

    store.save(doc, chunks, entities, probe)
    assert store.count() == 1

    # Simulate server restart with a brand new store instance
    reloaded = SQLiteDocumentStore(db_path=db).load_all()
    assert doc.doc_id in reloaded
    assert reloaded[doc.doc_id]["document"].metadata.filename == "sample_invoice_in.txt"
    assert len(reloaded[doc.doc_id]["chunks"]) == len(chunks)
    assert reloaded[doc.doc_id]["probe"]["overall_score"] == probe["overall_score"]


def test_workspace_and_llm_providers():
    ws = client.get("/workspace")
    assert ws.status_code == 200
    assert "DocForge 3-Pane Pro" in ws.text

    prov = client.get("/api/agent/providers")
    assert prov.status_code == 200
    keys = set(prov.json()["providers"].keys())
    assert {"local-deterministic", "openai", "gemini", "ollama"}.issubset(keys)

    # Graceful fallback when provider key is missing
    run = client.post(
        "/api/agent/run",
        json={
            "query": "Summarize document",
            "config": {"provider": "openai", "model": "gpt-4o-mini"},
        },
    )
    assert run.status_code == 200
    assert "llm_provider_status" in run.json()
    assert client.delete("/api/agent/checkpoints").status_code == 200
