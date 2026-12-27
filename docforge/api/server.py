"""FastAPI REST server powering DocForge AI Studio, Hybrid RAG, Probe & Agents."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from docforge import __version__
from docforge.agents import (
    AgentConfig,
    PlannerExecutorAgent,
    SQLiteCheckpointer,
    SupervisorAgent,
    build_default_registry,
)
from docforge.agents.llm_provider import generate_llm_answer, provider_status
from docforge.core.config import settings
from docforge.core.schema import ChunkResult, DocumentResult, EntityExtraction, ProcessingOptions
from docforge.core.store import SQLiteDocumentStore
from docforge.engines import engine_router
from docforge.pipeline import (
    chunk_document,
    compare_documents,
    export_chunks_jsonl,
    export_html,
    export_json,
    export_markdown,
    export_tables_csv,
    extract_entities,
)
from docforge.probe import run_full_probe
from docforge.rag import HybridRetriever, build_context_window

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BASE_DIR.parent
WEB_DIR = BASE_DIR / "web"
SAMPLES_DIR = PROJECT_DIR / "samples"
DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description=(
        "Unified AI Document Probe Studio combining pluggable engines "
        "(Docling, PaddleOCR, MinerU, Marker, Unstructured, PyMuPDF, Native), "
        "SQLite Vector DB + Hybrid RRF Search + Re-ranking, PII/Quality/Risk Probe, "
        "and Supervisor + Planner–Executor Agents with SQLite Checkpointing."
    ),
)

import os

_cors_raw = os.getenv("DOCFORGE_CORS_ORIGINS", "*").strip()
_cors_origins = ["*"] if _cors_raw == "*" else [o.strip() for o in _cors_raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def optional_api_key_auth(request, call_next):
    required_key = os.getenv("DOCFORGE_API_KEY", "").strip()
    if required_key and request.url.path.startswith("/api/") and request.url.path != "/api/health":
        provided = request.headers.get("X-API-Key", "").strip()
        if provided != required_key:
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "Invalid or missing X-API-Key header"}, status_code=401)
    return await call_next(request)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

# Persistent SQLite document store + Vector DB + Checkpointer + Agent Orchestrator
_DOC_STORE = SQLiteDocumentStore(db_path=DATA_DIR / "docforge_docs.db")
_DOCS: dict[str, dict[str, Any]] = _DOC_STORE.load_all()
_RETRIEVER = HybridRetriever(db_path=DATA_DIR / "docforge_vectors.db")
for _rec in _DOCS.values():
    _RETRIEVER.lexical_index.add_document(_rec["document"], _rec["chunks"])
_CHECKPOINTER = SQLiteCheckpointer(db_path=DATA_DIR / "docforge_checkpoints.db")
_TOOL_REGISTRY = build_default_registry(
    docs_store=_DOCS,
    retriever=_RETRIEVER,
    run_probe_fn=run_full_probe,
    compare_fn=compare_documents,
)
_SUPERVISOR = SupervisorAgent()
_PLANNER = PlannerExecutorAgent(
    tool_registry=_TOOL_REGISTRY,
    checkpointer=_CHECKPOINTER,
    supervisor=_SUPERVISOR,
)

SAMPLE_LABELS = {
    "sample_invoice_in.txt": "GST Invoice (EN + Hindi)",
    "sample_research_paper.md": "AI Research Paper",
    "sample_contract_v1.md": "SaaS Contract v1",
    "sample_contract_v2.md": "SaaS Contract v2",
    "sample_metrics.csv": "Benchmarks CSV",
}


class ConfigUpdate(BaseModel):
    app_name: str | None = None
    author_name: str | None = None
    tagline: str | None = None


class ChunkRequest(BaseModel):
    doc_id: str
    chunk_size: int = 180
    chunk_overlap: int = 30
    strategy: str = "semantic"


class CompareRequest(BaseModel):
    doc_id_a: str
    doc_id_b: str


class HybridSearchRequest(BaseModel):
    query: str
    top_k: int = 6
    use_rerank: bool = True
    max_context_tokens: int = 1200
    doc_id: str | None = None


class AgentRunRequest(BaseModel):
    query: str
    doc_id: str | None = None
    doc_id_b: str | None = None
    config: AgentConfig = AgentConfig()


class ReviewUpdate(BaseModel):
    approved: bool = False
    fields: list[dict[str, Any]] = []
    reviewer_note: str = ""


_REVIEWS_PATH = DATA_DIR / "docforge_reviews.json"


def _load_reviews() -> dict[str, Any]:
    if _REVIEWS_PATH.exists():
        try:
            return json.loads(_REVIEWS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_reviews(reviews: dict[str, Any]) -> None:
    _REVIEWS_PATH.write_text(json.dumps(reviews, indent=2, ensure_ascii=False), encoding="utf-8")


def _store_and_return(doc: DocumentResult, options: ProcessingOptions) -> dict[str, Any]:
    chunks: list[ChunkResult] = chunk_document(
        doc,
        chunk_size=options.chunk_size,
        chunk_overlap=options.chunk_overlap,
        strategy=options.chunk_strategy,
    )
    entities: EntityExtraction = extract_entities(doc, doc_type_hint=options.doc_type_hint)
    probe: dict[str, Any] = run_full_probe(doc, entities=entities)
    payload = {
        "document": doc,
        "chunks": chunks,
        "entities": entities,
        "probe": probe,
    }
    _DOCS[doc.doc_id] = payload
    _DOC_STORE.save(doc, chunks, entities, probe)
    _RETRIEVER.index_document(doc, chunks)
    return {
        "document": doc.model_dump(),
        "chunks": [c.model_dump() for c in chunks],
        "entities": entities.model_dump(),
        "probe": probe,
    }


@app.get("/")
def serve_index():
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return PlainTextResponse("DocForge AI Web UI not found.", status_code=404)
    return FileResponse(str(index_file))


@app.get("/workspace")
def serve_workspace():
    ws_file = WEB_DIR / "workspace.html"
    if not ws_file.exists():
        return PlainTextResponse("3-Pane Pro Workspace not found.", status_code=404)
    return FileResponse(str(ws_file))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "version": __version__,
        "indexed": _RETRIEVER.stats(),
        "tools_count": len(_TOOL_REGISTRY.list_tools()),
        "checkpoints_count": len(_CHECKPOINTER.list_runs(limit=100)),
    }


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return settings.model_dump()


@app.post("/api/config")
def update_config(body: ConfigUpdate) -> dict[str, Any]:
    if body.app_name is not None and body.app_name.strip():
        settings.app_name = body.app_name.strip()
    if body.author_name is not None and body.author_name.strip():
        settings.author_name = body.author_name.strip()
    if body.tagline is not None:
        settings.tagline = body.tagline.strip()
    return settings.model_dump()


@app.get("/api/engines")
def list_engines() -> dict[str, Any]:
    engines = [e.model_dump() for e in engine_router.list_engines()]
    return {"engines": engines}


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    items = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.is_file():
                items.append({
                    "filename": p.name,
                    "label": SAMPLE_LABELS.get(p.name, p.name),
                    "size_bytes": p.stat().st_size,
                })
    return {"samples": items}


@app.post("/api/samples/{filename}/process")
def process_sample(filename: str, options: ProcessingOptions | None = None) -> dict[str, Any]:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid sample filename")
    path = SAMPLES_DIR / filename
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail=f"Sample '{filename}' not found")
    opts = options or ProcessingOptions(chunk_size=180, chunk_overlap=30)
    doc = engine_router.process(path, opts, original_filename=filename)
    return _store_and_return(doc, opts)


@app.post("/api/process")
async def process_upload(
    file: UploadFile = File(...),
    options_json: str = Form("{}"),
) -> dict[str, Any]:
    try:
        opts_data = json.loads(options_json) if options_json else {}
        opts = ProcessingOptions(**opts_data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid options: {exc}") from exc

    content = await file.read()
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.max_file_size_mb}MB limit",
        )

    suffix = Path(file.filename or "upload.txt").suffix or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        doc = engine_router.process(
            tmp_path,
            opts,
            original_filename=file.filename or tmp_path.name,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    return _store_and_return(doc, opts)


@app.post("/api/chunk")
def rechunk(body: ChunkRequest) -> dict[str, Any]:
    record = _DOCS.get(body.doc_id)
    if not record:
        raise HTTPException(status_code=404, detail="Document not found")
    doc: DocumentResult = record["document"]
    chunks = chunk_document(
        doc,
        chunk_size=body.chunk_size,
        chunk_overlap=body.chunk_overlap,
        strategy=body.strategy,
    )
    record["chunks"] = chunks
    _DOC_STORE.update_chunks(body.doc_id, chunks)
    _RETRIEVER.index_document(doc, chunks)
    return {"doc_id": body.doc_id, "chunks": [c.model_dump() for c in chunks]}


@app.get("/api/search")
def search(
    q: str = Query(..., min_length=1),
    top_k: int = Query(8, ge=1, le=50),
    doc_id: str | None = Query(None),
    rerank: bool = Query(True),
) -> dict[str, Any]:
    hits = _RETRIEVER.search(q, top_k=top_k, use_rerank=rerank, doc_id=doc_id)
    return {
        "query": q,
        "hits": hits,
        "stats": _RETRIEVER.stats(),
    }


@app.post("/api/rag/search")
def hybrid_rag_search(body: HybridSearchRequest) -> dict[str, Any]:
    hits = _RETRIEVER.search(
        body.query,
        top_k=body.top_k,
        use_rerank=body.use_rerank,
        doc_id=body.doc_id,
    )
    context = build_context_window(hits, max_tokens=body.max_context_tokens)
    return {
        "query": body.query,
        "hits": hits,
        "context": context,
        "stats": _RETRIEVER.stats(),
    }


@app.get("/api/rag/stats")
def rag_stats() -> dict[str, Any]:
    return _RETRIEVER.stats()


@app.get("/api/probe/{doc_id}")
def get_probe(doc_id: str) -> dict[str, Any]:
    rec = _DOCS.get(doc_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Document not found")
    if "probe" not in rec:
        rec["probe"] = run_full_probe(rec["document"], entities=rec.get("entities"))
    return rec["probe"]


@app.get("/api/agent/tools")
def list_agent_tools() -> dict[str, Any]:
    return {"tools": _TOOL_REGISTRY.list_tools()}


@app.get("/api/agent/providers")
def list_llm_providers() -> dict[str, Any]:
    return {"providers": provider_status()}


@app.post("/api/agent/run")
def run_agent(body: AgentRunRequest) -> dict[str, Any]:
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    result = _PLANNER.run(
        query=body.query.strip(),
        config=body.config,
        doc_id=body.doc_id,
        doc_id_b=body.doc_id_b,
    )
    if body.config.provider and body.config.provider.lower() != "local-deterministic":
        ctx_text = result.get("context_stats", {}).get("context_text", "")
        if not ctx_text and result.get("citations"):
            ctx_text = "\n".join(
                f"[{c.get('index', i+1)}] {c.get('filename','')}: {c.get('snippet','')}"
                for i, c in enumerate(result["citations"])
            )
        llm_text, llm_status = generate_llm_answer(body.query.strip(), ctx_text, body.config)
        result["llm_provider_status"] = llm_status
        if llm_text:
            result["answer"] = llm_text
    else:
        result["llm_provider_status"] = "local-deterministic"
    return result


@app.get("/api/agent/checkpoints")
def list_checkpoints(limit: int = Query(30, ge=1, le=100)) -> dict[str, Any]:
    return {"runs": _CHECKPOINTER.list_runs(limit=limit)}


@app.get("/api/agent/checkpoints/{run_id}")
def get_checkpoint(run_id: str) -> dict[str, Any]:
    run = _CHECKPOINTER.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Checkpoint run not found")
    return run


@app.delete("/api/agent/checkpoints")
def clear_checkpoints() -> dict[str, str]:
    _CHECKPOINTER.clear()
    return {"status": "cleared"}


@app.post("/api/compare")
def compare(body: CompareRequest) -> dict[str, Any]:
    rec_a = _DOCS.get(body.doc_id_a)
    rec_b = _DOCS.get(body.doc_id_b)
    if not rec_a or not rec_b:
        raise HTTPException(status_code=404, detail="One or both documents not found")
    return compare_documents(rec_a["document"], rec_b["document"])


@app.get("/api/history")
def get_history() -> dict[str, Any]:
    docs = []
    for doc_id, rec in reversed(list(_DOCS.items())):
        doc: DocumentResult = rec["document"]
        docs.append({
            "doc_id": doc_id,
            "filename": doc.metadata.filename,
            "engine_used": doc.metadata.engine_used,
            "page_count": doc.metadata.page_count,
            "word_count": doc.metadata.word_count,
            "table_count": len(doc.tables),
            "chunk_count": len(rec["chunks"]),
            "overall_score": rec.get("probe", {}).get("overall_score"),
            "processed_at": doc.metadata.processed_at,
        })
    return {"documents": docs}


@app.get("/api/history/{doc_id}")
def get_history_item(doc_id: str) -> dict[str, Any]:
    rec = _DOCS.get(doc_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Document not found")
    return {
        "document": rec["document"].model_dump(),
        "chunks": [c.model_dump() for c in rec["chunks"]],
        "entities": rec["entities"].model_dump(),
        "probe": rec.get("probe"),
    }


@app.delete("/api/history")
def clear_history() -> dict[str, str]:
    _DOCS.clear()
    _DOC_STORE.clear()
    _RETRIEVER.clear()
    return {"status": "cleared"}


@app.get("/api/review/{doc_id}")
def get_review(doc_id: str) -> dict[str, Any]:
    if doc_id not in _DOCS:
        raise HTTPException(status_code=404, detail="Document not found")
    reviews = _load_reviews()
    return reviews.get(doc_id, {"doc_id": doc_id, "approved": False, "fields": [], "reviewer_note": ""})


@app.post("/api/review/{doc_id}")
def save_review(doc_id: str, body: ReviewUpdate) -> dict[str, Any]:
    if doc_id not in _DOCS:
        raise HTTPException(status_code=404, detail="Document not found")
    reviews = _load_reviews()
    record = {
        "doc_id": doc_id,
        "approved": body.approved,
        "fields": body.fields,
        "reviewer_note": body.reviewer_note,
    }
    reviews[doc_id] = record
    _save_reviews(reviews)
    return record


@app.get("/api/export/{doc_id}/{fmt}")
def export_doc(doc_id: str, fmt: str) -> Response:
    rec = _DOCS.get(doc_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Document not found")
    doc: DocumentResult = rec["document"]
    chunks: list[ChunkResult] = rec["chunks"]
    stem = Path(doc.metadata.filename).stem

    fmt_lower = fmt.lower()
    if fmt_lower in ("md", "markdown"):
        return Response(
            content=export_markdown(doc),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}.md"'},
        )
    if fmt_lower == "json":
        return Response(
            content=export_json(doc),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}.json"'},
        )
    if fmt_lower == "html":
        return Response(
            content=export_html(doc),
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}.html"'},
        )
    if fmt_lower == "csv":
        return Response(
            content=export_tables_csv(doc),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_tables.csv"'},
        )
    if fmt_lower == "jsonl":
        return Response(
            content=export_chunks_jsonl(doc, chunks),
            media_type="application/x-ndjson; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_chunks.jsonl"'},
        )
    if fmt_lower == "redacted":
        probe = rec.get("probe") or run_full_probe(doc, entities=rec.get("entities"))
        redacted_text = probe.get("pii", {}).get("redacted_preview", doc.plain_text)
        return Response(
            content=redacted_text,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_redacted.txt"'},
        )
    if fmt_lower in ("probe-html", "audit"):
        probe = rec.get("probe") or run_full_probe(doc, entities=rec.get("entities"))
        pii = probe.get("pii", {})
        qual = probe.get("quality", {})
        risk = probe.get("risk", {})
        flags_html = "".join(
            f"<li><strong>{f.get('severity','').upper()}</strong> [{f.get('code','')}] — {f.get('message','')}</li>"
            for f in risk.get("flags", [])
        ) or "<li>No risk flags detected.</li>"
        report_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Probe Audit Report — {doc.metadata.filename}</title>
<style>body{{font-family:Inter,system-ui,sans-serif;max-width:860px;margin:32px auto;padding:0 20px;color:#0f172a;line-height:1.5}}
.card{{border:1px solid #e2e8f0;border-radius:12px;padding:18px;margin-bottom:16px;background:#f8fafc}}
h1{{margin:0 0 4px}} .score{{font-size:32px;font-weight:800;color:#0f766e}} pre{{background:#fff;border:1px solid #e2e8f0;padding:12px;border-radius:8px;white-space:pre-wrap;font-size:12px}}</style>
</head><body>
<h1>DocForge AI — Probe Audit Report</h1>
<p style="color:#64748b">Document: <strong>{doc.metadata.filename}</strong> · Engine: {doc.metadata.engine_used} · Words: {doc.metadata.word_count}</p>
<div class="card"><div class="score">{probe.get('overall_score',0)} / 100</div><p>{probe.get('summary','')}</p></div>
<div class="card"><h3>Quality Grade: {qual.get('grade','—')} ({qual.get('quality_score',0)}/100)</h3>
<p>Tables: {qual.get('table_count',0)} · Headings: {qual.get('heading_count',0)} · Formulas: {qual.get('formula_count',0)}</p></div>
<div class="card"><h3>Risk &amp; Anomaly Flags ({len(risk.get('flags',[]))})</h3><ul>{flags_html}</ul></div>
<div class="card"><h3>PII Findings ({pii.get('total_findings',0)} · Risk: {pii.get('risk_level','low').upper()})</h3>
<pre>{pii.get('redacted_preview','')}</pre></div>
</body></html>"""
        return Response(
            content=report_html,
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}_probe_audit.html"'},
        )
    raise HTTPException(status_code=400, detail=f"Unsupported export format: {fmt}")
