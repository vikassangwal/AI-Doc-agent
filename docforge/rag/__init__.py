"""Advanced offline RAG package for DocForge AI."""

from docforge.rag.context_manager import build_context_window
from docforge.rag.embeddings import (
    LocalHashEmbeddingProvider,
    cosine_similarity,
    embed_texts,
)
from docforge.rag.hybrid import HybridRetriever
from docforge.rag.reranker import rerank_hits
from docforge.rag.vector_store import SQLiteVectorStore

__all__ = [
    "LocalHashEmbeddingProvider",
    "SQLiteVectorStore",
    "HybridRetriever",
    "cosine_similarity",
    "embed_texts",
    "rerank_hits",
    "build_context_window",
]
