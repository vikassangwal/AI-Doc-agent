"""Agent LLM and orchestration configuration schema."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

DEFAULT_SYSTEM_PROMPT = (
    "You are DocForge Document Probe, a grounded enterprise document analysis assistant. "
    "Always verify facts against tool outputs, never fabricate missing figures or clauses, "
    "cite retrieved evidence using numbered markers like [1], [2], and clearly highlight "
    "security/PII findings, compliance risks, and numerical discrepancies."
)


class AgentConfig(BaseModel):
    """Runtime configuration for DocForge agentic orchestration."""

    system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT)
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    max_context_tokens: int = Field(default=1200, ge=200, le=16000)
    top_k: int = Field(default=5, ge=1, le=20)
    use_rerank: bool = True
    use_supervisor: bool = True
    use_planner: bool = True
    provider: Literal["local-deterministic", "openai", "gemini", "ollama"] = (
        "local-deterministic"
    )
    model: str = "docforge-probe-local"
