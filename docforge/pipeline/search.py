"""Fast 100% offline BM25-inspired hybrid search index supporting Latin and Devanagari."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from docforge.core.schema import ChunkResult, DocumentResult, SearchHit

# Matches Latin/Unicode alphanumeric tokens and Devanagari (Hindi) words including combining marks.
_TOKEN_RE = re.compile(
    r"[\u0900-\u097F]+(?:[\u0900-\u097F\u200C\u200D]*)|[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*"
)


def _tokenize(text: str) -> list[str]:
    if not text:
        return []
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _make_snippet(text: str, query_tokens: list[str], max_len: int = 240) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean

    lower = clean.lower()
    best_pos = -1
    for tok in query_tokens:
        pos = lower.find(tok)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos

    if best_pos == -1:
        return clean[:max_len].rstrip() + "..."

    start = max(0, best_pos - max_len // 3)
    end = min(len(clean), start + max_len)
    if end - start < max_len:
        start = max(0, end - max_len)

    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[start:end].strip()}{suffix}"


@dataclass
class _IndexedChunk:
    doc_id: str
    filename: str
    chunk_id: str
    text: str
    heading: str | None
    page: int
    tokens: list[str]
    tf: Counter[str] = field(default_factory=Counter)
    heading_tokens: set[str] = field(default_factory=set)


class DocumentIndex:
    """In-memory BM25-inspired hybrid search index over chunked documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[_IndexedChunk] = []
        self._doc_filenames: dict[str, str] = {}
        self._df: Counter[str] = Counter()
        self._total_len: int = 0

    def _rebuild_stats(self) -> None:
        self._df = Counter()
        self._total_len = 0
        for item in self._chunks:
            self._total_len += len(item.tokens)
            for term in item.tf.keys():
                self._df[term] += 1

    def add_document(self, doc: DocumentResult, chunks: list[ChunkResult]) -> None:
        """Index (or re-index) a document and its chunks."""
        self.remove_document(doc.doc_id)
        filename = doc.metadata.filename
        self._doc_filenames[doc.doc_id] = filename

        for chunk in chunks:
            tokens = _tokenize(f"{chunk.heading or ''} {chunk.text}")
            heading_tokens = set(_tokenize(chunk.heading or ""))
            tf = Counter(tokens)
            indexed = _IndexedChunk(
                doc_id=doc.doc_id,
                filename=filename,
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                heading=chunk.heading,
                page=chunk.page,
                tokens=tokens,
                tf=tf,
                heading_tokens=heading_tokens,
            )
            self._chunks.append(indexed)
            self._total_len += len(tokens)
            for term in tf.keys():
                self._df[term] += 1

    def remove_document(self, doc_id: str) -> None:
        """Remove a document and all of its chunks from the index."""
        if doc_id not in self._doc_filenames and not any(c.doc_id == doc_id for c in self._chunks):
            return
        self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
        self._doc_filenames.pop(doc_id, None)
        self._rebuild_stats()

    def clear(self) -> None:
        """Remove all indexed documents and statistics."""
        self._chunks.clear()
        self._doc_filenames.clear()
        self._df.clear()
        self._total_len = 0

    def search(
        self,
        query: str,
        top_k: int = 8,
        doc_id: str | None = None,
    ) -> list[SearchHit]:
        """Search indexed chunks using BM25 + phrase/heading hybrid boosting."""
        query_clean = (query or "").strip()
        if not query_clean or not self._chunks:
            return []

        q_tokens = _tokenize(query_clean)
        if not q_tokens:
            return []

        unique_q_tokens = list(dict.fromkeys(q_tokens))
        n_docs = len(self._chunks)
        avgdl = self._total_len / n_docs if n_docs > 0 else 1.0
        query_lower = query_clean.lower()

        scored_hits: list[SearchHit] = []
        for item in self._chunks:
            if doc_id is not None and item.doc_id != doc_id:
                continue

            dl = len(item.tokens)
            if dl == 0:
                continue

            score = 0.0
            heading_hits = 0
            for term in unique_q_tokens:
                freq = item.tf.get(term, 0)
                if freq == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(avgdl, 1e-9)))
                score += idf * (freq * (self.k1 + 1.0)) / denom
                if term in item.heading_tokens:
                    heading_hits += 1

            if score <= 0.0:
                continue

            # Hybrid boosts for heading matches and exact phrase matches
            if heading_hits:
                score += 0.35 * heading_hits
            if len(unique_q_tokens) > 1 and query_lower in item.text.lower():
                score += 1.0

            scored_hits.append(
                SearchHit(
                    doc_id=item.doc_id,
                    filename=item.filename,
                    chunk_id=item.chunk_id,
                    score=round(score, 4),
                    snippet=_make_snippet(item.text, unique_q_tokens),
                    heading=item.heading,
                    page=item.page,
                )
            )

        scored_hits.sort(key=lambda h: h.score, reverse=True)
        return scored_hits[: max(0, top_k)]

    def stats(self) -> dict[str, int | float]:
        """Return summary statistics about the current index."""
        n_chunks = len(self._chunks)
        return {
            "documents": len(self._doc_filenames),
            "chunks": n_chunks,
            "vocabulary_size": len(self._df),
            "total_tokens": self._total_len,
            "avg_chunk_tokens": round(self._total_len / n_chunks, 2) if n_chunks else 0.0,
        }
