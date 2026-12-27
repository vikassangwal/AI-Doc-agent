"""Phase 2 integration tests: Hybrid RAG, Vector DB, Reranker, Probe, and Agents."""

from __future__ import annotations

from fastapi.testclient import TestClient

from docforge.api.server import app

client = TestClient(app)


def test_phase2_end_to_end():
    # Process invoice & contract samples
    inv = client.post("/api/samples/sample_invoice_in.txt/process", json={"engine": "auto"})
    assert inv.status_code == 200
    inv_data = inv.json()
    inv_id = inv_data["document"]["doc_id"]
    assert "probe" in inv_data
    assert 0 <= inv_data["probe"]["overall_score"] <= 100
    assert inv_data["probe"]["pii"]["total_findings"] >= 1

    # Direct Probe endpoint
    probe_resp = client.get(f"/api/probe/{inv_id}")
    assert probe_resp.status_code == 200
    assert probe_resp.json()["quality"]["grade"] in ("A", "B", "C", "D")

    # Hybrid RAG Search (BM25 + SQLite Vector DB + RRF + Rerank + Context Window)
    rag_resp = client.post(
        "/api/rag/search",
        json={"query": "GSTIN grand total tax", "top_k": 5, "use_rerank": True, "max_context_tokens": 600},
    )
    assert rag_resp.status_code == 200
    rag_data = rag_resp.json()
    assert len(rag_data["hits"]) >= 1
    assert "rerank_score" in rag_data["hits"][0]
    assert rag_data["context"]["used_tokens"] <= 600

    # Agent Tool Registry
    tools_resp = client.get("/api/agent/tools")
    assert tools_resp.status_code == 200
    tool_names = {t["function"]["name"] for t in tools_resp.json()["tools"]}
    assert {"hybrid_search", "probe_security_pii", "probe_quality_and_risk"}.issubset(tool_names)

    # Agent Run (Supervisor + Planner–Executor + SQLite Checkpointing)
    run_resp = client.post(
        "/api/agent/run",
        json={
            "query": "Audit PII, PAN, GSTIN, and secrets in this document",
            "doc_id": inv_id,
            "config": {
                "system_prompt": "Cite every finding carefully.",
                "temperature": 0.4,
                "max_context_tokens": 800,
                "use_rerank": True,
                "use_supervisor": True,
                "use_planner": True,
            },
        },
    )
    assert run_resp.status_code == 200
    run_data = run_resp.json()
    assert run_data["supervisor_route"]["agent_role"] == "security_pii_auditor"
    assert len(run_data["trace"]) >= 1
    run_id = run_data["run_id"]

    # Checkpoints persistence & replay
    cp_list = client.get("/api/agent/checkpoints")
    assert cp_list.status_code == 200
    assert any(r["run_id"] == run_id for r in cp_list.json()["runs"])

    cp_item = client.get(f"/api/agent/checkpoints/{run_id}")
    assert cp_item.status_code == 200
    assert cp_item.json()["run_id"] == run_id

    # Clean up test state
    assert client.delete("/api/agent/checkpoints").status_code == 200
    assert client.delete("/api/history").status_code == 200
