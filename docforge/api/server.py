"""FastAPI REST server powering DocForge AI API and interactive Web UI studio."""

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
from docforge.core.config import settings
from docforge.core.schema import ChunkResult, DocumentResult, EntityExtraction, ProcessingOptions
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

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"
SAMPLES_DIR = BASE_DIR.parent / "samples"

app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description=(
        "Unified AI Document Intelligence Studio combining pluggable engines "
        "(Docling, PaddleOCR, MinerU, Marker, Unstructured, PyMuPDF, Native) "
        "with RAG chunking, structured extraction, offline semantic search, and diff."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

# In-memory session store & offline BM25 search index
_DOCS: dict[str, dict[str, Any]] = {}
_INDEX = DocumentIndex()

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


def _store_and_return(doc: DocumentResult, options: ProcessingOptions) -> dict[str, Any]:
    chunks: list[ChunkResult] = chunk_document(
        doc,
        chunk_size=options.chunk_size,
        chunk_overlap=options.chunk_overlap,
        strategy=options.chunk_strategy,
    )
    entities: EntityExtraction = extract_entities(doc, doc_type_hint=options.doc_type_hint)
    payload = {
        "document": doc,
        "chunks": chunks,
        "entities": entities,
    }
    _DOCS[doc.doc_id] = payload
    _INDEX.add_document(doc, chunks)
    return {
        "document": doc.model_dump(),
        "chunks": [c.model_dump() for c in chunks],
        "entities": entities.model_dump(),
    }


@app.get("/")
def serve_index():
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return PlainTextResponse("DocForge AI Web UI not found.", status_code=404)
    return FileResponse(str(index_file))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "version": __version__,
        "indexed": _INDEX.stats(),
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
    _INDEX.add_document(doc, chunks)
    return {"doc_id": body.doc_id, "chunks": [c.model_dump() for c in chunks]}


@app.get("/api/search")
def search(
    q: str = Query(..., min_length=1),
    top_k: int = Query(8, ge=1, le=50),
    doc_id: str | None = Query(None),
) -> dict[str, Any]:
    hits = _INDEX.search(q, top_k=top_k, doc_id=doc_id)
    return {
        "query": q,
        "hits": [h.model_dump() for h in hits],
        "stats": _INDEX.stats(),
    }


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
    }


@app.delete("/api/history")
def clear_history() -> dict[str, str]:
    _DOCS.clear()
    _INDEX.clear()
    return {"status": "cleared"}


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
    raise HTTPException(status_code=400, detail=f"Unsupported export format: {fmt}")
