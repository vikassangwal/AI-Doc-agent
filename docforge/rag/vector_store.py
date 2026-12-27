"""SQLite-backed dense vector store using stdlib sqlite3 and struct packing."""

from __future__ import annotations

import json
import sqlite3
import struct
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docforge.core.schema import ChunkResult, DocumentResult
from docforge.rag.embeddings import LocalHashEmbeddingProvider, cosine_similarity


def _pack_vector(vec: list[float]) -> bytes:
    """Serialize a float vector into compact little-endian float32 bytes."""
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vector(blob: bytes, dim: int) -> list[float]:
    """Deserialize little-endian float32 bytes back into a list of floats."""
    if not blob or dim <= 0:
        return []
    return list(struct.unpack(f"<{dim}f", blob))


def _make_snippet(text: str, max_len: int = 240) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_len:
        return clean
    return clean[:max_len].rstrip() + "..."


class SQLiteVectorStore:
    """Lightweight persistent vector store backed by SQLite."""

    def __init__(
        self,
        db_path: str | Path = "data/docforge_vectors.db",
        embedding_provider: LocalHashEmbeddingProvider | None = None,
    ) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._embedder = embedding_provider or LocalHashEmbeddingProvider()
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            ":memory:" if self._is_memory else str(self.db_path),
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    extension TEXT,
                    page_count INTEGER DEFAULT 1,
                    language TEXT DEFAULT 'auto',
                    engine_used TEXT DEFAULT 'native',
                    metadata_json TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    heading TEXT,
                    page INTEGER DEFAULT 1,
                    token_estimate INTEGER DEFAULT 0,
                    strategy TEXT DEFAULT 'semantic',
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)"
            )

    def upsert_document(
        self,
        doc: DocumentResult,
        chunks: list[ChunkResult],
        embeddings: list[list[float]] | None = None,
    ) -> None:
        """Insert or replace a document and all of its chunk embeddings."""
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("embeddings length must match chunks length")

        if embeddings is None:
            texts = [f"{c.heading or ''} {c.text}".strip() for c in chunks]
            embeddings = self._embedder.embed_texts(texts)

        now_iso = datetime.now(timezone.utc).isoformat()
        meta_json = json.dumps(doc.metadata.model_dump(), ensure_ascii=False)

        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, extension, page_count,
                    language, engine_used, metadata_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename=excluded.filename,
                    extension=excluded.extension,
                    page_count=excluded.page_count,
                    language=excluded.language,
                    engine_used=excluded.engine_used,
                    metadata_json=excluded.metadata_json,
                    updated_at=excluded.updated_at
                """,
                (
                    doc.doc_id,
                    doc.metadata.filename,
                    doc.metadata.extension,
                    doc.metadata.page_count,
                    doc.metadata.language,
                    doc.metadata.engine_used,
                    meta_json,
                    now_iso,
                ),
            )
            rows = [
                (
                    chunk.chunk_id,
                    doc.doc_id,
                    chunk.index,
                    chunk.text,
                    chunk.heading,
                    chunk.page,
                    chunk.token_estimate,
                    chunk.strategy,
                    len(vec),
                    _pack_vector(vec),
                )
                for chunk, vec in zip(chunks, embeddings)
            ]
            if rows:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO chunks (
                        chunk_id, doc_id, chunk_index, text, heading,
                        page, token_estimate, strategy, dim, vector
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

    def delete_document(self, doc_id: str) -> None:
        """Delete a document and all associated chunks."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def clear(self) -> None:
        """Remove all documents and chunks from the vector store."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM documents")

    def search(
        self,
        query_vector: list[float],
        top_k: int = 12,
        doc_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Perform exact cosine similarity search over stored chunk vectors."""
        if not query_vector or top_k <= 0:
            return []

        sql = """
            SELECT
                c.chunk_id, c.doc_id, d.filename, c.chunk_index,
                c.text, c.heading, c.page, c.token_estimate,
                c.strategy, c.dim, c.vector
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
        """
        params: tuple[Any, ...] = ()
        if doc_id is not None:
            sql += " WHERE c.doc_id = ?"
            params = (doc_id,)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        scored: list[dict[str, Any]] = []
        q_dim = len(query_vector)
        for row in rows:
            dim = int(row["dim"])
            if dim != q_dim:
                continue
            vec = _unpack_vector(row["vector"], dim)
            sim = cosine_similarity(query_vector, vec)
            text = row["text"]
            scored.append(
                {
                    "doc_id": row["doc_id"],
                    "filename": row["filename"],
                    "chunk_id": row["chunk_id"],
                    "page": int(row["page"] or 1),
                    "heading": row["heading"],
                    "text": text,
                    "snippet": _make_snippet(text),
                    "score": round(sim, 6),
                    "vector_score": round(sim, 6),
                    "token_estimate": int(row["token_estimate"] or 0),
                    "strategy": row["strategy"],
                }
            )

        scored.sort(key=lambda h: h["vector_score"], reverse=True)
        return scored[:top_k]

    def get_chunk_texts(self, chunk_ids: list[str]) -> dict[str, str]:
        """Fetch full text for a list of chunk IDs."""
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT chunk_id, text FROM chunks WHERE chunk_id IN ({placeholders})",
                tuple(chunk_ids),
            ).fetchall()
        return {row["chunk_id"]: row["text"] for row in rows}

    def stats(self) -> dict[str, Any]:
        """Return summary statistics about the SQLite vector store."""
        with self._lock:
            doc_count = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

        size_bytes = 0
        if not self._is_memory and self.db_path.exists():
            size_bytes = self.db_path.stat().st_size

        return {
            "documents": int(doc_count),
            "chunks": int(chunk_count),
            "db_path": ":memory:" if self._is_memory else str(self.db_path),
            "db_size_bytes": int(size_bytes),
            "embedding_dim": self._embedder.dim,
            "embedding_model": self._embedder.name,
        }

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
