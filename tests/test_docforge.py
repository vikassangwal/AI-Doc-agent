"""Comprehensive integration & unit test suite for DocForge AI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from docforge.api.server import app
from docforge.core.schema import ProcessingOptions
from docforge.engines import engine_router
from docforge.pipeline import (
    DocumentIndex,
    chunk_document,
    compare_documents,
    export_chunks_jsonl,
    export_html,
    export_json,
    export_markdown,
    export_tables_csv,
    extract_entities,
)

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
client = TestClient(app)


def test_engines_registered():
    engines = engine_router.list_engines()
    ids = {e.id for e in engines}
    assert "native" in ids
    assert "docling" in ids
    assert "paddleocr" in ids
    assert "mineru" in ids
    assert "marker" in ids
    assert "unstructured" in ids
    assert "pymupdf" in ids
    native = engine_router.get_engine("native")
    assert native is not None and native.is_available()


def test_parse_invoice_and_extract_entities():
    invoice_path = SAMPLES_DIR / "sample_invoice_in.txt"
    doc = engine_router.process(invoice_path, ProcessingOptions(), original_filename=invoice_path.name)
    assert doc.metadata.word_count > 30
    assert "hi" in doc.metadata.detected_languages or "devanagari" in str(doc.metadata.detected_languages).lower() or doc.metadata.language

    ent = extract_entities(doc)
    assert ent.doc_type_detected == "invoice"
    assert len(ent.entities.get("gst_numbers", [])) >= 1
    assert len(ent.entities.get("emails", [])) >= 1
    assert len(ent.entities.get("amounts", [])) >= 1
    assert ent.confidence > 0.3


def test_parse_research_paper_and_chunking():
    paper = SAMPLES_DIR / "sample_research_paper.md"
    doc = engine_router.process(paper, ProcessingOptions(), original_filename=paper.name)
    assert len(doc.tables) >= 1
    assert len(doc.formulas) >= 1

    for strategy in ("semantic", "recursive", "sliding"):
        chunks = chunk_document(doc, chunk_size=120, chunk_overlap=20, strategy=strategy)
        assert len(chunks) >= 2
        assert all(c.word_count > 0 for c in chunks)
        assert all(c.token_estimate >= c.word_count for c in chunks)


def test_search_index_and_diff():
    v1 = engine_router.process(SAMPLES_DIR / "sample_contract_v1.md", ProcessingOptions(), "sample_contract_v1.md")
    v2 = engine_router.process(SAMPLES_DIR / "sample_contract_v2.md", ProcessingOptions(), "sample_contract_v2.md")

    idx = DocumentIndex()
    idx.add_document(v1, chunk_document(v1, chunk_size=120, chunk_overlap=20))
    idx.add_document(v2, chunk_document(v2, chunk_size=120, chunk_overlap=20))
    hits = idx.search("DPDP AI Data Processing")
    assert len(hits) >= 1
    assert hits[0].filename == "sample_contract_v2.md"

    diff = compare_documents(v1, v2)
    assert 0.0 < diff["similarity_ratio"] < 1.0
    assert diff["lines"]["added"] > 0 or diff["lines"]["removed"] > 0
    assert len(diff["hunks"]) > 0


def test_exporters():
    doc = engine_router.process(SAMPLES_DIR / "sample_metrics.csv", ProcessingOptions(), "sample_metrics.csv")
    chunks = chunk_document(doc)
    assert "Docling" in export_markdown(doc)
    assert doc.doc_id in export_json(doc)
    assert "<html" in export_html(doc).lower()
    assert "Latency_ms" in export_tables_csv(doc)
    assert doc.doc_id in export_chunks_jsonl(doc, chunks)


def test_api_end_to_end():
    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200

    engines_resp = client.get("/api/engines")
    assert engines_resp.status_code == 200
    assert len(engines_resp.json()["engines"]) == 7

    samples_resp = client.get("/api/samples")
    assert samples_resp.status_code == 200
    assert len(samples_resp.json()["samples"]) >= 5

    # Process invoice sample
    proc = client.post("/api/samples/sample_invoice_in.txt/process", json={"engine": "auto"})
    assert proc.status_code == 200
    doc_id = proc.json()["document"]["doc_id"]

    # Re-chunk
    rc = client.post("/api/chunk", json={"doc_id": doc_id, "chunk_size": 100, "chunk_overlap": 15, "strategy": "recursive"})
    assert rc.status_code == 200
    assert len(rc.json()["chunks"]) >= 1

    # Search
    sr = client.get("/api/search?q=GSTIN")
    assert sr.status_code == 200
    assert len(sr.json()["hits"]) >= 1

    # Export
    for fmt in ("markdown", "json", "html", "csv", "jsonl"):
        exp = client.get(f"/api/export/{doc_id}/{fmt}")
        assert exp.status_code == 200

    # Branding update
    cfg = client.post("/api/config", json={"app_name": "MyDocAI", "author_name": "Alex Dev"})
    assert cfg.status_code == 200
    assert cfg.json()["app_name"] == "MyDocAI"
    assert cfg.json()["author_name"] == "Alex Dev"
    # Reset branding back
    client.post("/api/config", json={"app_name": "DocForge AI", "author_name": "Your Name"})

    # File upload test
    up = client.post(
        "/api/process",
        files={"file": ("hello.md", b"# Hello World\n\nThis is a **test** document.", "text/markdown")},
        data={"options_json": '{"engine":"native"}'},
    )
    assert up.status_code == 200
    assert "Hello World" in up.json()["document"]["markdown"]

    # Clear history
    assert client.delete("/api/history").status_code == 200
