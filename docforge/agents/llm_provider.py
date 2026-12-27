"""Pluggable zero-dependency HTTP LLM provider adapter (OpenAI, Gemini, Ollama, Offline fallback)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from docforge.agents.llm_config import AgentConfig


def provider_status() -> dict[str, Any]:
    """Report which LLM providers are configured via environment variables."""
    return {
        "local-deterministic": {"available": True, "note": "Built-in offline grounded synthesizer"},
        "openai": {
            "available": bool(os.getenv("OPENAI_API_KEY")),
            "note": "Set OPENAI_API_KEY (and optional OPENAI_BASE_URL)",
        },
        "gemini": {
            "available": bool(os.getenv("GEMINI_API_KEY")),
            "note": "Set GEMINI_API_KEY",
        },
        "ollama": {
            "available": bool(os.getenv("OLLAMA_HOST")),
            "note": "Set OLLAMA_HOST (default http://localhost:11434)",
        },
    }


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 20) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def generate_llm_answer(
    query: str,
    context_text: str,
    config: AgentConfig,
) -> tuple[str | None, str]:
    """Call an external/local LLM provider if configured.

    Returns (answer_text_or_None, status_note). Never raises; returns None to trigger offline fallback.
    """
    provider = (config.provider or "local-deterministic").lower().strip()
    if provider == "local-deterministic":
        return None, "local-deterministic"

    user_prompt = (
        f"Question: {query}\n\n"
        f"Grounded Context (cite using [1], [2], etc.):\n{context_text or 'No retrieved chunks.'}"
    )

    try:
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                return None, "fallback: OPENAI_API_KEY not set"
            base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
            model = config.model if config.model and config.model != "docforge-probe-local" else "gpt-4o-mini"
            data = _http_post_json(
                f"{base_url}/chat/completions",
                {
                    "model": model,
                    "temperature": config.temperature,
                    "max_tokens": min(1024, max(200, config.max_context_tokens // 2)),
                    "messages": [
                        {"role": "system", "content": config.system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                headers={"Authorization": f"Bearer {api_key}"},
            )
            text = data["choices"][0]["message"]["content"].strip()
            return text, f"openai:{model}"

        if provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                return None, "fallback: GEMINI_API_KEY not set"
            model = config.model if config.model and config.model != "docforge-probe-local" else "gemini-2.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            data = _http_post_json(
                url,
                {
                    "system_instruction": {"parts": [{"text": config.system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": config.temperature},
                },
                headers={},
            )
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return text, f"gemini:{model}"

        if provider == "ollama":
            host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
            model = config.model if config.model and config.model != "docforge-probe-local" else "llama3.2"
            data = _http_post_json(
                f"{host}/api/chat",
                {
                    "model": model,
                    "stream": False,
                    "options": {"temperature": config.temperature},
                    "messages": [
                        {"role": "system", "content": config.system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                headers={},
                timeout=15,
            )
            text = data["message"]["content"].strip()
            return text, f"ollama:{model}"

    except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError) as exc:
        return None, f"fallback ({provider} unavailable: {type(exc).__name__})"

    return None, f"fallback: unknown provider '{provider}'"
