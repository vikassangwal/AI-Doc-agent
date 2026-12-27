"""Planner-Executor agent with Supervisor routing, context packing, synthesis, and SQLite checkpointing."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any

from docforge.agents.checkpoint import SQLiteCheckpointer
from docforge.agents.llm_config import AgentConfig
from docforge.agents.supervisor import SupervisorAgent
from docforge.agents.tools import ToolRegistry


def _summarize_tool_output(tool: str, payload: dict[str, Any]) -> str:
    if not payload.get("ok"):
        return f"Error: {payload.get('error', 'unknown error')}"
    res = payload.get("result")
    if not isinstance(res, dict):
        return "Completed"
    if res.get("error"):
        return f"Warning: {res['error']}"

    if tool == "list_documents":
        return f"Found {res.get('count', 0)} document(s)."
    if tool == "hybrid_search":
        return f"Retrieved {res.get('count', 0)} chunk(s) (rerank={res.get('use_rerank')})."
    if tool == "extract_entities":
        ext = res.get("extraction") or {}
        doc_type = ext.get("doc_type_detected", "general")
        kv_count = len(ext.get("key_values") or {})
        li_count = len(ext.get("line_items") or [])
        return f"Detected type={doc_type}, {kv_count} key-values, {li_count} line items."
    if tool == "probe_security_pii":
        sec = res.get("security") or {}
        findings = sec.get("findings") or sec.get("pii_findings") or sec.get("issues") or []
        return f"Security scan complete ({len(findings)} finding item(s) if listed)."
    if tool == "probe_quality_and_risk":
        report = res.get("probe_report") or {}
        score = report.get("overall_score") or report.get("quality_score")
        return f"Quality & risk probe complete (score={score})." if score is not None else "Quality & risk probe complete."
    if tool == "compare_documents":
        sim = res.get("similarity_ratio")
        lines = res.get("lines") or {}
        return f"Similarity={sim}, +{lines.get('added', 0)} / -{lines.get('removed', 0)} lines."
    return "Completed"


def _pack_context_window(
    query: str,
    hits: list[dict[str, Any]],
    max_tokens: int,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Pack search hits into a budgeted context window using docforge.rag.build_context_window when available."""
    if not hits:
        return "", [], {"used_tokens": 0, "max_tokens": max_tokens, "chunks_included": 0, "citations": 0}

    try:
        from docforge.rag import build_context_window  # type: ignore[import-not-found]

        packed = build_context_window(hits, max_tokens=max_tokens, query=query)
    except TypeError:
        from docforge.rag import build_context_window  # type: ignore[import-not-found]

        packed = build_context_window(hits, max_tokens=max_tokens)
    except Exception:  # noqa: BLE001
        packed = None

    if isinstance(packed, dict):
        context_text = str(packed.get("context_text") or packed.get("context") or "")
        raw_citations = (
            packed.get("included_citations")
            or packed.get("citations")
            or []
        )
        hit_by_chunk = {
            str(h.get("chunk_id") or ""): h for h in hits if isinstance(h, dict)
        }
        citations = []
        for idx, c in enumerate(raw_citations, start=1):
            if not isinstance(c, dict):
                continue
            chunk_id = str(c.get("chunk_id") or "")
            src_hit = hit_by_chunk.get(chunk_id, {})
            cite_num = c.get("citation_id") or c.get("index") or idx
            snippet = (
                c.get("snippet")
                or c.get("text")
                or src_hit.get("snippet")
                or src_hit.get("text")
                or ""
            )
            citations.append(
                {
                    **c,
                    "citation_id": cite_num,
                    "index": cite_num,
                    "score": c.get("score", src_hit.get("score", 0.0)),
                    "snippet": str(snippet)[:280],
                }
            )
        stats = dict(packed.get("stats") or packed.get("context_stats") or {})
        if not stats:
            stats = {
                "used_tokens": packed.get("used_tokens", len(context_text) // 4),
                "max_tokens": packed.get("max_tokens", max_tokens),
                "utilization_pct": packed.get("utilization_pct", 0.0),
                "dropped_count": packed.get("dropped_count", 0),
                "chunks_included": len(citations),
                "citations": len(citations),
            }
        return context_text, citations, stats

    # Clean deterministic fallback packer if docforge.rag is not loaded yet
    used_tokens = 0
    lines: list[str] = []
    citations = []
    for idx, hit in enumerate(hits, start=1):
        snippet = str(hit.get("snippet") or hit.get("text") or "").strip()
        if not snippet:
            continue
        est = max(1, len(snippet) // 4)
        if used_tokens + est > max_tokens and lines:
            break
        used_tokens += est
        filename = hit.get("filename") or hit.get("doc_id") or "document"
        page = hit.get("page", 1)
        heading = hit.get("heading")
        score = hit.get("score", 0.0)
        lines.append(f"[{idx}] ({filename}, p.{page}) {snippet}")
        citations.append(
            {
                "index": idx,
                "doc_id": hit.get("doc_id"),
                "filename": filename,
                "chunk_id": hit.get("chunk_id"),
                "page": page,
                "heading": heading,
                "score": score,
                "snippet": snippet[:280],
            }
        )
    return "\n\n".join(lines), citations, {
        "used_tokens": used_tokens,
        "max_tokens": max_tokens,
        "chunks_included": len(citations),
        "citations": len(citations),
        "truncated": len(citations) < len(hits),
    }


class PlannerExecutorAgent:
    """Multi-step Planner-Executor orchestrator with Supervisor routing and checkpointing."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        checkpointer: SQLiteCheckpointer | None = None,
        supervisor: SupervisorAgent | None = None,
    ) -> None:
        self.tool_registry = tool_registry
        self.checkpointer = checkpointer or SQLiteCheckpointer()
        self.supervisor = supervisor or SupervisorAgent()

    def _build_plan(
        self,
        query: str,
        route: dict[str, Any],
        config: AgentConfig,
        available_doc_ids: list[str],
        doc_id: str | None,
        doc_id_b: str | None,
    ) -> list[dict[str, Any]]:
        target_doc = doc_id or (available_doc_ids[0] if available_doc_ids else None)
        second_doc = doc_id_b or (
            available_doc_ids[1]
            if len(available_doc_ids) >= 2 and available_doc_ids[1] != target_doc
            else (available_doc_ids[0] if len(available_doc_ids) >= 2 else None)
        )

        if not config.use_planner:
            return [
                {
                    "step_id": 1,
                    "action": "Direct hybrid search over indexed documents",
                    "tool": "hybrid_search",
                    "args": {
                        "query": query,
                        "top_k": config.top_k,
                        "use_rerank": config.use_rerank,
                        "doc_id": target_doc if doc_id else None,
                    },
                }
            ]

        role = route.get("agent_role", "rag_qa_analyst")
        plan: list[dict[str, Any]] = [
            {
                "step_id": 1,
                "action": "Inventory available documents in workspace",
                "tool": "list_documents",
                "args": {},
            }
        ]
        step = 2

        if role == "security_pii_auditor":
            if target_doc:
                plan.append(
                    {
                        "step_id": step,
                        "action": f"Scan document {target_doc} for PII, secrets, and injection patterns",
                        "tool": "probe_security_pii",
                        "args": {"doc_id": target_doc},
                    }
                )
                step += 1
            plan.append(
                {
                    "step_id": step,
                    "action": "Retrieve supporting sensitive-content snippets",
                    "tool": "hybrid_search",
                    "args": {
                        "query": query,
                        "top_k": config.top_k,
                        "use_rerank": config.use_rerank,
                        "doc_id": target_doc if doc_id else None,
                    },
                }
            )
        elif role == "comparison_analyst":
            if target_doc and second_doc and target_doc != second_doc:
                plan.append(
                    {
                        "step_id": step,
                        "action": f"Compute diff and similarity between {target_doc} and {second_doc}",
                        "tool": "compare_documents",
                        "args": {"doc_id_a": target_doc, "doc_id_b": second_doc},
                    }
                )
                step += 1
            plan.append(
                {
                    "step_id": step,
                    "action": "Retrieve relevant clauses across documents for comparison",
                    "tool": "hybrid_search",
                    "args": {
                        "query": query,
                        "top_k": config.top_k,
                        "use_rerank": config.use_rerank,
                        "doc_id": None,
                    },
                }
            )
        elif role == "risk_compliance_auditor":
            if target_doc:
                plan.append(
                    {
                        "step_id": step,
                        "action": f"Run quality, invoice math, clause risk, and compliance probes on {target_doc}",
                        "tool": "probe_quality_and_risk",
                        "args": {"doc_id": target_doc},
                    }
                )
                step += 1
                plan.append(
                    {
                        "step_id": step,
                        "action": f"Extract structured financial/contract entities from {target_doc}",
                        "tool": "extract_entities",
                        "args": {"doc_id": target_doc},
                    }
                )
                step += 1
            plan.append(
                {
                    "step_id": step,
                    "action": "Retrieve exact passages backing risk and compliance claims",
                    "tool": "hybrid_search",
                    "args": {
                        "query": query,
                        "top_k": config.top_k,
                        "use_rerank": config.use_rerank,
                        "doc_id": target_doc if doc_id else None,
                    },
                }
            )
        elif role == "extraction_specialist":
            if target_doc:
                plan.append(
                    {
                        "step_id": step,
                        "action": f"Extract entities, key-values, and line items from {target_doc}",
                        "tool": "extract_entities",
                        "args": {"doc_id": target_doc},
                    }
                )
                step += 1
            plan.append(
                {
                    "step_id": step,
                    "action": "Retrieve contextual chunks verifying extracted fields",
                    "tool": "hybrid_search",
                    "args": {
                        "query": query,
                        "top_k": config.top_k,
                        "use_rerank": config.use_rerank,
                        "doc_id": target_doc if doc_id else None,
                    },
                }
            )
        else:
            plan.append(
                {
                    "step_id": step,
                    "action": "Run hybrid BM25 + semantic retrieval with reranking",
                    "tool": "hybrid_search",
                    "args": {
                        "query": query,
                        "top_k": config.top_k,
                        "use_rerank": config.use_rerank,
                        "doc_id": target_doc if doc_id else None,
                    },
                }
            )

        return plan

    def _synthesize(
        self,
        query: str,
        config: AgentConfig,
        route: dict[str, Any],
        tool_outputs: dict[str, Any],
        citations: list[dict[str, Any]],
        context_stats: dict[str, Any],
    ) -> str:
        role = route.get("agent_role", "rag_qa_analyst")
        parts: list[str] = []

        parts.append(f"### Document Probe Response (`{role}`)")
        parts.append(
            f"> **Mode:** `{config.provider}` (`{config.model}`) · "
            f"**Temperature:** `{config.temperature}` · "
            f"**Context:** `{context_stats.get('used_tokens', 0)}/{context_stats.get('max_tokens', config.max_context_tokens)}` tokens"
        )

        # Comparison summary
        cmp_res = tool_outputs.get("compare_documents")
        if isinstance(cmp_res, dict) and not cmp_res.get("error"):
            lines = cmp_res.get("lines") or {}
            words = cmp_res.get("words") or {}
            parts.append("#### Document Comparison")
            parts.append(
                f"- **{cmp_res.get('doc_a_name', cmp_res.get('doc_a_id'))}** vs "
                f"**{cmp_res.get('doc_b_name', cmp_res.get('doc_b_id'))}**"
            )
            parts.append(f"- **Similarity:** `{round(float(cmp_res.get('similarity_ratio', 0.0)) * 100, 1)}%`")
            parts.append(
                f"- **Line Changes:** `+{lines.get('added', 0)}` added, "
                f"`-{lines.get('removed', 0)}` removed, `{lines.get('unchanged', 0)}` unchanged"
            )
            if words:
                parts.append(f"- **Word Delta:** `{words.get('delta', 0):+d}` words")

        # Security / PII findings
        sec_res = tool_outputs.get("probe_security_pii")
        if isinstance(sec_res, dict) and not sec_res.get("error"):
            sec = sec_res.get("security") or {}
            parts.append("#### Security & PII Findings")
            if isinstance(sec, dict):
                summary_bits = []
                for key in ("pii_count", "secret_count", "injection_count", "risk_level", "score"):
                    if key in sec and sec[key] is not None:
                        summary_bits.append(f"**{key.replace('_', ' ').title()}:** `{sec[key]}`")
                if summary_bits:
                    parts.append("- " + " · ".join(summary_bits))
                findings = sec.get("findings") or sec.get("pii_findings") or sec.get("issues") or []
                if isinstance(findings, list) and findings:
                    for item in findings[:6]:
                        if isinstance(item, dict):
                            label = item.get("category") or item.get("type") or item.get("title") or "Finding"
                            sev = item.get("severity", "info")
                            detail = item.get("message") or item.get("description") or item.get("masked_value") or ""
                            parts.append(f"- **[{str(sev).upper()}] {label}:** {detail}")
                        else:
                            parts.append(f"- {item}")
                elif not summary_bits:
                    parts.append("- Security & PII probe executed; inspect tool trace for full structured report.")

        # Quality & Risk Probe
        probe_res = tool_outputs.get("probe_quality_and_risk")
        if isinstance(probe_res, dict) and not probe_res.get("error"):
            report = probe_res.get("probe_report") or {}
            parts.append("#### Quality, Risk & Compliance Probe")
            if isinstance(report, dict):
                score = report.get("overall_score") or report.get("quality_score")
                risk_level = report.get("risk_level") or report.get("grade")
                if score is not None or risk_level is not None:
                    parts.append(
                        f"- **Overall Score:** `{score}`"
                        + (f" · **Risk/Grade:** `{risk_level}`" if risk_level is not None else "")
                    )
                for list_key in ("checks", "findings", "risks", "anomalies", "issues", "recommendations"):
                    items = report.get(list_key)
                    if isinstance(items, list) and items:
                        parts.append(f"- **{list_key.title()} ({len(items)}):**")
                        for entry in items[:4]:
                            if isinstance(entry, dict):
                                title = entry.get("name") or entry.get("title") or entry.get("rule") or entry.get("category") or "Item"
                                status = entry.get("status") or entry.get("severity") or ""
                                msg = entry.get("message") or entry.get("detail") or entry.get("description") or ""
                                badge = f"[{status}] " if status else ""
                                parts.append(f"  - {badge}**{title}:** {msg}")
                            else:
                                parts.append(f"  - {entry}")

        # Structured Entity Extraction
        ext_res = tool_outputs.get("extract_entities")
        if isinstance(ext_res, dict) and not ext_res.get("error"):
            ext = ext_res.get("extraction") or {}
            parts.append("#### Extracted Structure")
            parts.append(
                f"- **Detected Document Type:** `{ext.get('doc_type_detected', 'general')}` "
                f"(confidence `{round(float(ext.get('confidence', 0.0)) * 100, 1)}%`)"
            )
            if ext.get("summary"):
                parts.append(f"- **Summary:** {ext['summary']}")
            kvs = ext.get("key_values") or {}
            if isinstance(kvs, dict) and kvs:
                kv_preview = list(kvs.items())[:8]
                parts.append("- **Key Values:** " + "; ".join(f"`{k}`: {v}" for k, v in kv_preview))
            line_items = ext.get("line_items") or []
            if line_items:
                parts.append(f"- **Line Items Detected:** `{len(line_items)}`")

        # Grounded Evidence & Citations
        if citations:
            parts.append("#### Grounded Evidence")
            for cit in citations:
                idx = cit.get("index", 1)
                fname = cit.get("filename") or cit.get("doc_id") or "document"
                page = cit.get("page", 1)
                snippet = str(cit.get("snippet") or "").replace("\n", " ").strip()
                if len(snippet) > 260:
                    snippet = snippet[:257] + "..."
                parts.append(f"- **[{idx}]** *{fname} (p.{page})*: {snippet}")
        else:
            parts.append("#### Grounded Evidence")
            parts.append(
                "- No indexed search chunks matched the query directly. "
                "Upload/index a document or adjust the query keywords."
            )

        # Temperature-aware analytical notes
        if config.temperature >= 0.7:
            parts.append("#### Analytical Insights")
            parts.append(
                f"- Consider cross-checking the highest-ranked evidence against upstream source tables for `{query[:60]}`."
            )
            if tool_outputs.get("probe_quality_and_risk") or tool_outputs.get("probe_security_pii"):
                parts.append(
                    "- Combine automated PII/risk findings with a human-in-the-loop sign-off before external sharing."
                )
            else:
                parts.append(
                    "- Try running a targeted **Risk & Compliance** or **Security & PII** probe on the cited document for deeper audit coverage."
                )

        # Honest synthesis note
        prompt_preview = (config.system_prompt or "").strip().splitlines()[0][:80]
        note = (
            f"---\n*Synthesized deterministically with `provider={config.provider}` "
            f"(no external LLM API key required). System persona: \"{prompt_preview}…\"*"
        )
        parts.append(note)
        return "\n\n".join(parts)

    def run(
        self,
        query: str,
        config: AgentConfig | None = None,
        doc_id: str | None = None,
        doc_id_b: str | None = None,
    ) -> dict[str, Any]:
        """Execute the full Supervisor -> Plan -> Execute -> Context Pack -> Synthesize -> Checkpoint pipeline."""
        start = time.perf_counter()
        cfg = config or AgentConfig()
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(timezone.utc).isoformat()

        # Pre-check available docs for supervisor & planning context
        list_res = self.tool_registry.call("list_documents", {})
        available_docs: list[dict[str, Any]] = []
        if list_res.get("ok") and isinstance(list_res.get("result"), dict):
            available_docs = list_res["result"].get("documents") or []
        available_doc_ids = [d["doc_id"] for d in available_docs if isinstance(d, dict) and d.get("doc_id")]

        # Step 1: Supervisor Routing
        if cfg.use_supervisor:
            supervisor_route = self.supervisor.route(query, available_doc_ids)
        else:
            supervisor_route = {
                "agent_role": "rag_qa_analyst",
                "intent": "direct_rag",
                "rationale": "Supervisor routing disabled; executing default RAG workflow.",
                "recommended_tools": ["hybrid_search"],
                "matched_signals": [],
            }

        # Step 2: Planner
        plan = self._build_plan(
            query=query,
            route=supervisor_route,
            config=cfg,
            available_doc_ids=available_doc_ids,
            doc_id=doc_id,
            doc_id_b=doc_id_b,
        )

        # Step 3: Executor
        trace: list[dict[str, Any]] = []
        tool_outputs: dict[str, Any] = {}
        search_hits: list[dict[str, Any]] = []

        for step in plan:
            step_start = time.perf_counter()
            tool_name = step["tool"]
            tool_args = step.get("args") or {}
            payload = self.tool_registry.call(tool_name, tool_args)
            step_ms = round((time.perf_counter() - step_start) * 1000.0, 2)

            status = "ok" if payload.get("ok") else "error"
            summary = _summarize_tool_output(tool_name, payload)
            trace.append(
                {
                    "step_id": step.get("step_id"),
                    "action": step.get("action"),
                    "tool": tool_name,
                    "args": tool_args,
                    "status": status,
                    "duration_ms": step_ms,
                    "summary": summary,
                }
            )
            if payload.get("ok"):
                tool_outputs[tool_name] = payload.get("result")
                if tool_name == "hybrid_search" and isinstance(payload.get("result"), dict):
                    search_hits = payload["result"].get("hits") or []

        # Step 4: Context Window Packing
        context_text, citations, context_stats = _pack_context_window(
            query=query,
            hits=search_hits,
            max_tokens=cfg.max_context_tokens,
        )

        # Step 5: Grounded Synthesis
        answer = self._synthesize(
            query=query,
            config=cfg,
            route=supervisor_route,
            tool_outputs=tool_outputs,
            citations=citations,
            context_stats=context_stats,
        )

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        run_status = "completed" if all(t["status"] == "ok" for t in trace) else "completed_with_warnings"

        run_data: dict[str, Any] = {
            "run_id": run_id,
            "query": query,
            "config": cfg.model_dump(),
            "supervisor_route": supervisor_route,
            "plan": plan,
            "trace": trace,
            "answer": answer,
            "citations": citations,
            "context_text": context_text,
            "context_stats": context_stats,
            "status": run_status,
            "created_at": created_at,
            "duration_ms": duration_ms,
        }

        # Step 6: Checkpointing
        self.checkpointer.save_run(run_data)
        return run_data
