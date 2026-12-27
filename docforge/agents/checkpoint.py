"""SQLite checkpointer for persisting agentic orchestration runs and traces."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SQLiteCheckpointer:
    """Thread-safe SQLite persistence layer for agent execution runs."""

    def __init__(self, db_path: str | Path = "data/docforge_checkpoints.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    supervisor_route TEXT,
                    plan_json TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    context_stats_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    duration_ms REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_agent_runs_created_at
                ON agent_runs (created_at DESC)
                """
            )

    @staticmethod
    def _dumps(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, default=str)

    @staticmethod
    def _loads(raw: str | None, fallback: Any) -> Any:
        if not raw:
            return fallback
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return fallback

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        supervisor_raw = row["supervisor_route"]
        supervisor_parsed = self._loads(supervisor_raw, supervisor_raw)
        return {
            "run_id": row["run_id"],
            "query": row["query"],
            "config": self._loads(row["config_json"], {}),
            "supervisor_route": supervisor_parsed,
            "plan": self._loads(row["plan_json"], []),
            "trace": self._loads(row["trace_json"], []),
            "answer": row["answer"],
            "citations": self._loads(row["citations_json"], []),
            "context_stats": self._loads(row["context_stats_json"], {}),
            "status": row["status"],
            "created_at": row["created_at"],
            "duration_ms": row["duration_ms"],
        }

    def save_run(self, run_data: dict[str, Any]) -> str:
        """Persist an agent execution run and return its run_id."""
        run_id = str(run_data.get("run_id") or f"run_{uuid.uuid4().hex[:12]}")
        query = str(run_data.get("query") or "")
        config_obj = run_data.get("config_json", run_data.get("config", {}))
        supervisor_obj = run_data.get("supervisor_route", "")
        plan_obj = run_data.get("plan_json", run_data.get("plan", []))
        trace_obj = run_data.get("trace_json", run_data.get("trace", []))
        answer = str(run_data.get("answer") or "")
        citations_obj = run_data.get("citations_json", run_data.get("citations", []))
        context_stats_obj = run_data.get(
            "context_stats_json", run_data.get("context_stats", {})
        )
        status = str(run_data.get("status") or "completed")
        created_at = str(
            run_data.get("created_at") or datetime.now(timezone.utc).isoformat()
        )
        duration_ms = float(run_data.get("duration_ms") or 0.0)

        config_json = (
            config_obj if isinstance(config_obj, str) else self._dumps(config_obj)
        )
        supervisor_str = (
            supervisor_obj
            if isinstance(supervisor_obj, str)
            else self._dumps(supervisor_obj)
        )
        plan_json = plan_obj if isinstance(plan_obj, str) else self._dumps(plan_obj)
        trace_json = trace_obj if isinstance(trace_obj, str) else self._dumps(trace_obj)
        citations_json = (
            citations_obj
            if isinstance(citations_obj, str)
            else self._dumps(citations_obj)
        )
        context_stats_json = (
            context_stats_obj
            if isinstance(context_stats_obj, str)
            else self._dumps(context_stats_obj)
        )

        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO agent_runs (
                    run_id, query, config_json, supervisor_route, plan_json,
                    trace_json, answer, citations_json, context_stats_json,
                    status, created_at, duration_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    query,
                    config_json,
                    supervisor_str,
                    plan_json,
                    trace_json,
                    answer,
                    citations_json,
                    context_stats_json,
                    status,
                    created_at,
                    round(duration_ms, 2),
                ),
            )
        return run_id

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch a single saved run by run_id."""
        cur = self._conn.execute(
            "SELECT * FROM agent_runs WHERE run_id = ?", (run_id,)
        )
        row = cur.fetchone()
        return self._row_to_dict(row) if row else None

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        """List recent agent runs ordered newest first."""
        safe_limit = max(1, min(int(limit), 500))
        cur = self._conn.execute(
            "SELECT * FROM agent_runs ORDER BY created_at DESC LIMIT ?",
            (safe_limit,),
        )
        return [self._row_to_dict(row) for row in cur.fetchall()]

    def delete_run(self, run_id: str) -> bool:
        """Delete a single run by run_id."""
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM agent_runs WHERE run_id = ?", (run_id,)
            )
        return cur.rowcount > 0

    def clear(self) -> int:
        """Delete all saved runs."""
        with self._conn:
            cur = self._conn.execute("DELETE FROM agent_runs")
        return cur.rowcount

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()
