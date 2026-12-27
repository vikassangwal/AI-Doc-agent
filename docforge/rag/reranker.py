"""Transparent rule-based reranker for hybrid RAG search hits."""

from __future__ import annotations

from typing import Any

from docforge.rag.embeddings import tokenize


def rerank_hits(
    query: str,
    hits: list[dict[str, Any]],
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Rerank retrieval hits using transparent multi-signal lexical/structural scoring.

    Signals combined:
    - base score (`rrf_score`, else `score` or `vector_score`)
    - query term coverage across chunk text + heading
    - exact multi-word phrase match bonus
    - heading term match bonus
    - length/density normalization

    Each returned hit dict is copied and enriched with `rerank_score` and
    `rerank_reasons` (list of short explanation strings).
    """
    if not hits or top_k <= 0:
        return []

    query_clean = (query or "").strip()
    query_lower = query_clean.lower()
    q_tokens = tokenize(query_clean)
    unique_q = list(dict.fromkeys(q_tokens))
    n_q = len(unique_q)

    reranked: list[dict[str, Any]] = []
    for raw_hit in hits:
        hit = dict(raw_hit)
        reasons: list[str] = []

        # Base retrieval score (normalize RRF scores slightly so signals balance well)
        if hit.get("rrf_score") is not None:
            raw_base = float(hit["rrf_score"])
            base_contrib = raw_base * 10.0  # ~0.16..0.33 for top ranks with rrf_k=60
            reasons.append(f"base_rrf:{raw_base:.4f}")
        else:
            raw_base = float(hit.get("score") or hit.get("vector_score") or 0.0)
            base_contrib = raw_base
            reasons.append(f"base_score:{raw_base:.4f}")

        heading = hit.get("heading") or ""
        body_text = hit.get("text") or hit.get("snippet") or ""
        combined_text = f"{heading} {body_text}".strip()
        combined_lower = combined_text.lower()

        doc_tokens = tokenize(combined_text)
        doc_token_set = set(doc_tokens)
        heading_token_set = set(tokenize(heading))

        # Query term coverage
        coverage_contrib = 0.0
        if n_q > 0:
            matched = sum(1 for tok in unique_q if tok in doc_token_set)
            coverage = matched / n_q
            coverage_contrib = coverage * 0.6
            if matched > 0:
                reasons.append(f"term_coverage:{int(round(coverage * 100))}% ({matched}/{n_q})")

        # Exact phrase bonus
        phrase_contrib = 0.0
        if n_q > 1 and query_lower and query_lower in combined_lower:
            phrase_contrib = 0.45
            reasons.append("exact_phrase")

        # Heading match bonus
        heading_contrib = 0.0
        if n_q > 0 and heading_token_set:
            h_matched = sum(1 for tok in unique_q if tok in heading_token_set)
            if h_matched > 0:
                heading_ratio = h_matched / n_q
                heading_contrib = heading_ratio * 0.35
                reasons.append(f"heading_match:{h_matched}/{n_q}")

        # Length & term-density normalization
        density_contrib = 0.0
        token_count = len(doc_tokens)
        if token_count > 0:
            if token_count < 8:
                density_contrib -= 0.08
                reasons.append("short_chunk_penalty")
            elif token_count > 600:
                density_contrib -= 0.05
                reasons.append("long_chunk_penalty")

            if n_q > 0:
                hits_count = sum(1 for t in doc_tokens if t in unique_q)
                density = min(1.0, hits_count / max(token_count, 1))
                if density > 0.02:
                    bonus = min(0.15, density * 1.2)
                    density_contrib += bonus
                    reasons.append(f"term_density:{density:.2f}")

        total_score = base_contrib + coverage_contrib + phrase_contrib + heading_contrib + density_contrib
        hit["rerank_score"] = round(total_score, 6)
        hit["rerank_reasons"] = reasons
        reranked.append(hit)

    reranked.sort(key=lambda h: h["rerank_score"], reverse=True)
    return reranked[:top_k]
