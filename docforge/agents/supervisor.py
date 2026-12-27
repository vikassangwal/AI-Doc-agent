"""Intent-based Supervisor Agent for routing document probe queries."""

from __future__ import annotations

import re
from typing import Any

_ROUTE_RULES: list[dict[str, Any]] = [
    {
        "agent_role": "security_pii_auditor",
        "intent": "security_pii_audit",
        "keywords": [
            r"\bpii\b",
            r"\baadhaar\b",
            r"\badhaar\b",
            r"\bpan\b",
            r"\bgstin\b",
            r"\bsecret\b",
            r"\bsecrets\b",
            r"\bleak\b",
            r"\bleaks\b",
            r"\bredact\b",
            r"\bredaction\b",
            r"\bprivacy\b",
            r"\bcredential\b",
            r"\btoken\b",
            r"\bapi\s*key\b",
            r"\bpassword\b",
            r"\bssn\b",
            r"\bprompt\s*injection\b",
        ],
        "recommended_tools": [
            "list_documents",
            "probe_security_pii",
            "hybrid_search",
        ],
        "rationale": (
            "Query requests privacy, PII (Aadhaar/PAN/GSTIN), secret-leak, or redaction inspection; "
            "routing to the Security & PII Auditor."
        ),
    },
    {
        "agent_role": "comparison_analyst",
        "intent": "document_comparison",
        "keywords": [
            r"\bcompare\b",
            r"\bcomparison\b",
            r"\bdiff\b",
            r"\bchange\b",
            r"\bchanges\b",
            r"\bchanged\b",
            r"\bv1\b",
            r"\bv2\b",
            r"\bdifference\b",
            r"\bdifferences\b",
            r"\bversus\b",
            r"\bvs\.?\b",
            r"\bredline\b",
            r"\bdelta\b",
        ],
        "recommended_tools": [
            "list_documents",
            "compare_documents",
            "hybrid_search",
        ],
        "rationale": (
            "Query asks to compare or identify changes between document versions; "
            "routing to the Comparison Analyst."
        ),
    },
    {
        "agent_role": "risk_compliance_auditor",
        "intent": "risk_compliance_audit",
        "keywords": [
            r"\binvoice\s*math\b",
            r"\btotal\b",
            r"\bsubtotal\b",
            r"\bgst\b",
            r"\bcgst\b",
            r"\bsgst\b",
            r"\bigst\b",
            r"\btax\b",
            r"\bcontract\b",
            r"\bsla\b",
            r"\brisk\b",
            r"\brisks\b",
            r"\bclause\b",
            r"\bclauses\b",
            r"\bdpdp\b",
            r"\banomaly\b",
            r"\banomalies\b",
            r"\bcompliance\b",
            r"\bliability\b",
            r"\bindemnit",
            r"\btermination\b",
            r"\bdiscrepanc",
            r"\bmath\b",
            r"\bmismatch\b",
            r"\bquality\b",
            r"\baudit\b",
        ],
        "recommended_tools": [
            "list_documents",
            "probe_quality_and_risk",
            "extract_entities",
            "hybrid_search",
        ],
        "rationale": (
            "Query targets invoice arithmetic, tax/GST checks, contract clauses, SLA terms, "
            "DPDP compliance, or anomaly detection; routing to the Risk & Compliance Auditor."
        ),
    },
    {
        "agent_role": "extraction_specialist",
        "intent": "structured_extraction",
        "keywords": [
            r"\bextract\b",
            r"\bextraction\b",
            r"\bentity\b",
            r"\bentities\b",
            r"\bjson\b",
            r"\bschema\b",
            r"\bfield\b",
            r"\bfields\b",
            r"\bline\s*item\b",
            r"\bline\s*items\b",
            r"\bkey[\s-]*value\b",
            r"\bstructured\b",
            r"\bparse\b",
            r"\bmetadata\b",
        ],
        "recommended_tools": [
            "list_documents",
            "extract_entities",
            "hybrid_search",
        ],
        "rationale": (
            "Query requests structured field, entity, schema, JSON, or line-item extraction; "
            "routing to the Extraction Specialist."
        ),
    },
]


class SupervisorAgent:
    """Routes incoming queries to the most appropriate specialist agent role."""

    def route(self, query: str, doc_ids: list[str] | None = None) -> dict[str, Any]:
        """Classify a user query and return routing metadata."""
        q = (query or "").strip().lower()
        available_docs = list(doc_ids or [])

        best_rule: dict[str, Any] | None = None
        best_score = 0
        matched_terms: list[str] = []

        for rule in _ROUTE_RULES:
            hits = []
            for pattern in rule["keywords"]:
                m = re.search(pattern, q, re.IGNORECASE)
                if m:
                    hits.append(m.group(0))
            if len(hits) > best_score:
                best_score = len(hits)
                best_rule = rule
                matched_terms = hits

        if best_rule and best_score > 0:
            tools = list(best_rule["recommended_tools"])
            rationale = best_rule["rationale"]
            if best_rule["agent_role"] == "comparison_analyst" and len(available_docs) < 2:
                rationale += (
                    " Fewer than two documents are currently available, so fallback search "
                    "will inspect available content."
                )
            return {
                "agent_role": best_rule["agent_role"],
                "intent": best_rule["intent"],
                "rationale": rationale,
                "recommended_tools": tools,
                "matched_signals": matched_terms,
            }

        return {
            "agent_role": "rag_qa_analyst",
            "intent": "grounded_qa",
            "rationale": (
                "General Q&A, summary, explanation, or search query; "
                "routing to the Grounded RAG Q&A Analyst."
            ),
            "recommended_tools": [
                "list_documents",
                "hybrid_search",
            ],
            "matched_signals": [],
        }
