"""Persistent SQLite document store for parsed DocumentResult, chunks, entities, and probe reports."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docforge.core.schema import ChunkResult, DocumentResult, EntityExtraction


class SQLiteDocumentStore:
    """Stores processed documents on disk so Library, Diff, and Exports survive server restarts."""

    def __init__(self, db_path: str | Path = "data/docforge_docs.db") -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    document_json TEXT NOT NULL,
                    chunks_json TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    probe_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def save(
        self,
        doc: DocumentResult,
        chunks: list[ChunkResult],
        entities: EntityExtraction,
        probe: dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents (doc_id, filename, document_json, chunks_json, entities_json, probe_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename=excluded.filename,
                    document_json=excluded.document_json,
                    chunks_json=excluded.chunks_json,
                    entities_json=excluded.entities_json,
                    probe_json=excluded.probe_json,
                    updated_at=excluded.updated_at
                """,
                (
                    doc.doc_id,
                    doc.metadata.filename,
                    doc.model_dump_json(),
                    json.dumps([c.model_dump() for c in chunks], ensure_ascii=False),
                    entities.model_dump_json(),
                    json.dumps(probe, ensure_ascii=False),
                    now,
                ),
            )
            self._conn.commit()

    def update_chunks(self, doc_id: str, chunks: list[ChunkResult]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "UPDATE documents SET chunks_json = ?, updated_at = ? WHERE doc_id = ?",
                (json.dumps([c.model_dump() for c in chunks], ensure_ascii=False), now, doc_id),
            )
            self._conn.commit()

    def load_all(self) -> dict[str, dict[str, Any]]:
        """Reload all persisted documents into the in-memory dict format used by ToolRegistry & FastAPI."""
        records: dict[str, dict[str, Any]] = {}
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_id, document_json, chunks_json, entities_json, probe_json FROM documents ORDER BY updated_at ASC"
            ).fetchall()
        for row in rows:
            doc = DocumentResult.model_validate_json(row["document_json"])
            chunks = [ChunkResult.model_validate(c) for c in json.loads(row["chunks_json"])]
            entities = EntityExtraction.model_validate_json(row["entities_json"])
            probe = json.loads(row["probe_json"])
            records[row["doc_id"]] = {
                "document": doc,
                "chunks": chunks,
                "entities": entities,
                "probe": probe,
            }
        return records

    def delete(self, doc_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self._conn.commit()

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM documents")
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()
            return int(row[0]) if row else 0
