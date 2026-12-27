"""Tool definitions, OpenAI-style registry, and default DocForge agent tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


def _to_plain(obj: Any) -> Any:
    """Convert Pydantic models or dataclasses cleanly to plain JSON-serializable values."""
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(item) for item in obj]
    return obj


@dataclass
class ToolDef:
    """Metadata and executable handler for an agent tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry storing executable tools and exposing OpenAI function-calling schemas."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDef] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        func: Callable[..., Any],
    ) -> ToolDef:
        tool = ToolDef(
            name=name,
            description=description,
            parameters=parameters,
            func=func,
        )
        self._tools[name] = tool
        return tool

    def get(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    def list_tools(self) -> list[dict[str, Any]]:
        """Return registered tools in OpenAI function-calling schema format."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def call(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a registered tool and return a normalized result dict."""
        tool = self._tools.get(name)
        if tool is None:
            return {
                "ok": False,
                "tool": name,
                "error": f"Unknown tool: {name}",
            }
        call_args = dict(args or {})
        try:
            raw_result = tool.func(**call_args)
            return {
                "ok": True,
                "tool": name,
                "result": _to_plain(raw_result),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "tool": name,
                "error": f"{type(exc).__name__}: {exc}",
            }


def _resolve_doc(docs_store: dict[str, Any], doc_id: str | None) -> tuple[str | None, Any]:
    if not docs_store:
        return None, None
    if doc_id and doc_id in docs_store:
        return doc_id, docs_store[doc_id]
    if doc_id is None:
        first_id = next(iter(docs_store))
        return first_id, docs_store[first_id]
    return doc_id, None


def _doc_summary(doc_id: str, doc: Any) -> dict[str, Any]:
    meta = getattr(doc, "metadata", None)
    if meta is not None:
        return {
            "doc_id": doc_id,
            "filename": getattr(meta, "filename", doc_id),
            "extension": getattr(meta, "extension", ""),
            "page_count": getattr(meta, "page_count", 1),
            "word_count": getattr(meta, "word_count", 0),
            "engine_used": getattr(meta, "engine_used", "unknown"),
            "tables_count": len(getattr(doc, "tables", []) or []),
        }
    if isinstance(doc, dict):
        m = doc.get("metadata", {}) or {}
        return {
            "doc_id": doc_id,
            "filename": m.get("filename", doc.get("filename", doc_id)),
            "extension": m.get("extension", ""),
            "page_count": m.get("page_count", 1),
            "word_count": m.get("word_count", 0),
            "engine_used": m.get("engine_used", "unknown"),
            "tables_count": len(doc.get("tables", []) or []),
        }
    return {"doc_id": doc_id, "filename": str(doc_id)}


def build_default_registry(
    docs_store: dict[str, Any],
    retriever: Any = None,
    run_probe_fn: Callable[[Any], Any] | None = None,
    compare_fn: Callable[[Any, Any], Any] | None = None,
) -> ToolRegistry:
    """Build the default DocForge tool registry backed by live store/retriever/probe functions."""
    registry = ToolRegistry()

    def list_documents() -> dict[str, Any]:
        items = [_doc_summary(doc_id, doc) for doc_id, doc in docs_store.items()]
        return {
            "count": len(items),
            "documents": items,
        }

    def hybrid_search(
        query: str,
        top_k: int = 5,
        use_rerank: bool = True,
        doc_id: str | None = None,
    ) -> dict[str, Any]:
        if retriever is None:
            return {"query": query, "hits": [], "warning": "No retriever configured."}

        search_fn = getattr(retriever, "search", None)
        if not callable(search_fn):
            return {"query": query, "hits": [], "warning": "Retriever has no search() method."}

        try:
            hits = search_fn(
                query=query,
                top_k=top_k,
                use_rerank=use_rerank,
                doc_id=doc_id,
            )
        except TypeError:
            try:
                hits = search_fn(query, top_k=top_k, doc_id=doc_id)
            except TypeError:
                hits = search_fn(query, top_k)

        normalized_hits = _to_plain(hits) or []
        return {
            "query": query,
            "top_k": top_k,
            "use_rerank": use_rerank,
            "doc_id": doc_id,
            "count": len(normalized_hits),
            "hits": normalized_hits,
        }

    def extract_entities(doc_id: str | None = None) -> dict[str, Any]:
        resolved_id, doc = _resolve_doc(docs_store, doc_id)
        if doc is None:
            return {"error": f"Document not found: {doc_id}"}

        from docforge.pipeline.extractor import extract_entities as _extract_entities

        result = _extract_entities(doc)
        return {
            "doc_id": resolved_id,
            "extraction": _to_plain(result),
        }

    def _run_probe_report(doc_id: str | None = None) -> tuple[str | None, dict[str, Any] | None, str | None]:
        resolved_id, doc = _resolve_doc(docs_store, doc_id)
        if doc is None:
            return resolved_id, None, f"Document not found: {doc_id}"
        if run_probe_fn is not None:
            report = _to_plain(run_probe_fn(doc))
            return resolved_id, report if isinstance(report, dict) else {"report": report}, None
        try:
            from docforge.probe import run_document_probe  # type: ignore[import-not-found]

            report = _to_plain(run_document_probe(doc))
            return resolved_id, report if isinstance(report, dict) else {"report": report}, None
        except Exception as exc:  # noqa: BLE001
            return resolved_id, None, f"Probe unavailable: {type(exc).__name__}: {exc}"

    def probe_security_pii(doc_id: str | None = None) -> dict[str, Any]:
        resolved_id, report, err = _run_probe_report(doc_id)
        if err:
            return {"doc_id": resolved_id, "error": err}
        assert report is not None
        security = report.get("security") or report.get("pii") or {}
        if not security:
            security = {
                k: v
                for k, v in report.items()
                if any(tok in k.lower() for tok in ("pii", "secret", "security", "inject", "redact"))
            }
        return {
            "doc_id": resolved_id,
            "security": security or report,
            "risk_score": report.get("risk_score"),
            "overall_score": report.get("overall_score"),
        }

    def probe_quality_and_risk(doc_id: str | None = None) -> dict[str, Any]:
        resolved_id, report, err = _run_probe_report(doc_id)
        if err:
            return {"doc_id": resolved_id, "error": err}
        assert report is not None
        return {
            "doc_id": resolved_id,
            "probe_report": report,
        }

    def compare_documents(doc_id_a: str, doc_id_b: str) -> dict[str, Any]:
        doc_a = docs_store.get(doc_id_a)
        doc_b = docs_store.get(doc_id_b)
        if doc_a is None or doc_b is None:
            missing = [d for d, obj in ((doc_id_a, doc_a), (doc_id_b, doc_b)) if obj is None]
            return {"error": f"Document(s) not found: {', '.join(missing)}"}

        fn = compare_fn
        if fn is None:
            from docforge.pipeline.diff import compare_documents as _compare_documents

            fn = _compare_documents
        return _to_plain(fn(doc_a, doc_b))

    registry.register(
        name="list_documents",
        description="List all ingested documents currently available in the workspace.",
        parameters={"type": "object", "properties": {}, "required": []},
        func=list_documents,
    )
    registry.register(
        name="hybrid_search",
        description="Run hybrid BM25 + semantic search over document chunks with optional reranking.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text."},
                "top_k": {"type": "integer", "description": "Number of hits to return.", "default": 5},
                "use_rerank": {"type": "boolean", "description": "Enable reranking.", "default": True},
                "doc_id": {"type": "string", "description": "Optional document ID filter."},
            },
            "required": ["query"],
        },
        func=hybrid_search,
    )
    registry.register(
        name="extract_entities",
        description="Extract structured entities, key-value pairs, line items, and summary from a document.",
        parameters={
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Target document ID."},
            },
            "required": [],
        },
        func=extract_entities,
    )
    registry.register(
        name="probe_security_pii",
        description="Scan a document for PII (Aadhaar, PAN, GSTIN, email, phone), secrets, and prompt injections.",
        parameters={
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Target document ID."},
            },
            "required": [],
        },
        func=probe_security_pii,
    )
    registry.register(
        name="probe_quality_and_risk",
        description="Run full quality, invoice arithmetic, contract/SLA clause, compliance, and anomaly probes.",
        parameters={
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Target document ID."},
            },
            "required": [],
        },
        func=probe_quality_and_risk,
    )
    registry.register(
        name="compare_documents",
        description="Compare two ingested documents and return similarity ratio, deltas, and diff hunks.",
        parameters={
            "type": "object",
            "properties": {
                "doc_id_a": {"type": "string", "description": "First (baseline) document ID."},
                "doc_id_b": {"type": "string", "description": "Second (updated) document ID."},
            },
            "required": ["doc_id_a", "doc_id_b"],
        },
        func=compare_documents,
    )

    return registry
