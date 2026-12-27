"""Context window packer with deduplication and numbered citations."""

from __future__ import annotations

from typing import Any


def _estimate_tokens(text: str) -> int:
    return max(1, int(len((text or "").split()) * 1.3))


def build_context_window(
    hits: list[dict[str, Any]],
    max_tokens: int = 1200,
) -> dict[str, Any]:
    """Greedily pack unique retrieval hits into a token-budgeted citation context.

    Returns a dictionary containing:
    - `context_text`: formatted numbered citations `[1] ...`
    - `used_tokens`: total estimated tokens used
    - `max_tokens`: configured token budget
    - `utilization_pct`: percentage of budget used (0..100)
    - `included_citations`: list of citation metadata dicts
    - `dropped_count`: number of hits excluded due to dedup or token budget
    """
    budget = max(0, int(max_tokens))
    seen_chunks: set[str] = set()
    included_citations: list[dict[str, Any]] = []
    context_blocks: list[str] = []
    used_tokens = 0
    dropped_count = 0

    for hit in hits:
        chunk_id = str(hit.get("chunk_id") or "")
        if chunk_id and chunk_id in seen_chunks:
            dropped_count += 1
            continue

        body = (hit.get("text") or hit.get("snippet") or "").strip()
        if not body:
            dropped_count += 1
            continue

        filename = hit.get("filename") or "unknown"
        page = hit.get("page", 1)
        heading = hit.get("heading")
        cite_num = len(included_citations) + 1

        header = f"[{cite_num}] ({filename}, p.{page}"
        if heading:
            header += f" — {heading}"
        header += ")"
        block = f"{header}\n{body}"
        est_tokens = _estimate_tokens(block)

        if used_tokens + est_tokens > budget:
            dropped_count += 1
            continue

        if chunk_id:
            seen_chunks.add(chunk_id)
        context_blocks.append(block)
        used_tokens += est_tokens
        included_citations.append(
            {
                "citation_id": cite_num,
                "doc_id": hit.get("doc_id"),
                "filename": filename,
                "chunk_id": chunk_id,
                "page": page,
                "heading": heading,
                "token_estimate": est_tokens,
            }
        )

    utilization_pct = round((used_tokens / budget) * 100.0, 2) if budget > 0 else 0.0
    return {
        "context_text": "\n\n".join(context_blocks),
        "used_tokens": used_tokens,
        "max_tokens": budget,
        "utilization_pct": utilization_pct,
        "included_citations": included_citations,
        "dropped_count": dropped_count,
    }
