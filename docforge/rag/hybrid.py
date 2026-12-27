"""Hybrid retriever combining BM25 lexical search and dense vector search via RRF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docforge.core.schema import ChunkResult, DocumentResult
from docforge.pipeline.search import DocumentIndex
from docforge.rag.embeddings import LocalHashEmbeddingProvider
from docforge.rag.reranker import rerank_hits
from docforge.rag.vector_store import SQLiteVectorStore


class HybridRetriever:
    """Combines BM25 (`DocumentIndex`) and dense cosine (`SQLiteVectorStore`) using RRF."""

    def __init__(
        self,
        db_path: str | Path = "data/docforge_vectors.db",
        embedding_provider: LocalHashEmbeddingProvider | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.embedder = embedding_provider or LocalHashEmbeddingProvider()
        self.lexical_index = DocumentIndex(k1=k1, b=b)
        self.vector_store = SQLiteVectorStore(
            db_path=db_path,
            embedding_provider=self.embedder,
        )

    def index_document(self, doc: DocumentResult, chunks: list[ChunkResult]) -> None:
        """Index a document and its chunks in both BM25 and SQLite vector stores."""
        self.lexical_index.add_document(doc, chunks)
        self.vector_store.upsert_document(doc, chunks)

    def remove_document(self, doc_id: str) -> None:
        """Remove a document from both lexical and vector indexes."""
        self.lexical_index.remove_document(doc_id)
        self.vector_store.delete_document(doc_id)

    def clear(self) -> None:
        """Clear both lexical and vector indexes."""
        self.lexical_index.clear()
        self.vector_store.clear()

    def search(
        self,
        query: str,
        top_k: int = 6,
        use_rerank: bool = True,
        rrf_k: int = 60,
        doc_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run hybrid BM25 + dense vector retrieval fused with Reciprocal Rank Fusion (RRF)."""
        query_clean = (query or "").strip()
        if not query_clean or top_k <= 0:
            return []

        candidate_k = max(top_k * 3, 20)

        # 1. Lexical BM25 search
        bm25_hits = self.lexical_index.search(
            query_clean,
            top_k=candidate_k,
            doc_id=doc_id,
        )

        # 2. Dense vector search
        query_vec = self.embedder.embed(query_clean)
        vector_hits = self.vector_store.search(
            query_vec,
            top_k=candidate_k,
            doc_id=doc_id,
        )

        if not bm25_hits and not vector_hits:
            return []

        # 3. Fuse by chunk_id using Reciprocal Rank Fusion (RRF)
        fused_by_id: dict[str, dict[str, Any]] = {}

        for rank, hit in enumerate(bm25_hits, start=1):
            entry = fused_by_id.setdefault(
                hit.chunk_id,
                {
                    "doc_id": hit.doc_id,
                    "filename": hit.filename,
                    "chunk_id": hit.chunk_id,
                    "page": hit.page,
                    "heading": hit.heading,
                    "snippet": hit.snippet,
                    "text": "",
                    "bm25_rank": None,
                    "vector_rank": None,
                    "vector_score": 0.0,
                    "rrf_score": 0.0,
                    "rerank_score": None,
                    "rerank_reasons": [],
                },
            )
            entry["bm25_rank"] = rank
            entry["rrf_score"] += 1.0 / (rrf_k + rank)

        for rank, vhit in enumerate(vector_hits, start=1):
            cid = vhit["chunk_id"]
            entry = fused_by_id.setdefault(
                cid,
                {
                    "doc_id": vhit["doc_id"],
                    "filename": vhit["filename"],
                    "chunk_id": cid,
                    "page": vhit["page"],
                    "heading": vhit["heading"],
                    "snippet": vhit["snippet"],
                    "text": vhit.get("text", ""),
                    "bm25_rank": None,
                    "vector_rank": None,
                    "vector_score": 0.0,
                    "rrf_score": 0.0,
                    "rerank_score": None,
                    "rerank_reasons": [],
                },
            )
            entry["vector_rank"] = rank
            entry["vector_score"] = round(float(vhit.get("vector_score", 0.0)), 6)
            entry["rrf_score"] += 1.0 / (rrf_k + rank)
            if not entry.get("text") and vhit.get("text"):
                entry["text"] = vhit["text"]

        # Backfill full text for BM25-only hits so reranking & context window get full content
        missing_text_ids = [cid for cid, item in fused_by_id.items() if not item.get("text")]
        if missing_text_ids:
            text_map = self.vector_store.get_chunk_texts(missing_text_ids)
            for cid, full_text in text_map.items():
                fused_by_id[cid]["text"] = full_text

        fused_hits = list(fused_by_id.values())
        for item in fused_hits:
            item["rrf_score"] = round(item["rrf_score"], 6)

        fused_hits.sort(key=lambda h: h["rrf_score"], reverse=True)

        if use_rerank:
            return rerank_hits(query_clean, fused_hits, top_k=top_k)

        return fused_hits[:top_k]

    def stats(self) -> dict[str, Any]:
        """Return combined lexical and vector index statistics."""
        return {
            "lexical": self.lexical_index.stats(),
            "vector": self.vector_store.stats(),
            "embedding_dim": self.embedder.dim,
            "embedding_model": self.embedder.name,
        }
