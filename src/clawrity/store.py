"""SQLite-backed storage for tasks.

Uses only the stdlib ``sqlite3`` module — no ORM, no extra dependency.
The database file lives at ``~/.clawrity/data.db`` by default.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from clawrity.task import Priority, Status, Task

_DEFAULT_DB_PATH = Path.home() / ".clawrity" / "data.db"

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS tasks (
    id                  TEXT PRIMARY KEY,
    title               TEXT NOT NULL,
    description         TEXT NOT NULL DEFAULT '',
    status              TEXT NOT NULL DEFAULT 'inbox',
    priority            TEXT NOT NULL DEFAULT 'none',
    acceptance_criteria TEXT NOT NULL DEFAULT '',
    parent_id           TEXT REFERENCES tasks(id),
    tags                TEXT NOT NULL DEFAULT '',
    due_date            TEXT,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);
"""


class TaskStore:
    """Thin wrapper around an SQLite database for CRUD on :class:`Task`."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._path = Path(db_path) if db_path else _DEFAULT_DB_PATH
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)

    # -- write ---------------------------------------------------------------

    def save(self, task: Task) -> None:
        """Insert or replace a task (upsert)."""
        d = task.to_db_dict()
        self._conn.execute(
            """
            INSERT INTO tasks (
                id, title, description, status, priority,
                acceptance_criteria, parent_id, tags, due_date,
                created_at, updated_at
            ) VALUES (
                :id, :title, :description, :status, :priority,
                :acceptance_criteria, :parent_id, :tags, :due_date,
                :created_at, :updated_at
            )
            ON CONFLICT(id) DO UPDATE SET
                title=excluded.title,
                description=excluded.description,
                status=excluded.status,
                priority=excluded.priority,
                acceptance_criteria=excluded.acceptance_criteria,
                parent_id=excluded.parent_id,
                tags=excluded.tags,
                due_date=excluded.due_date,
                updated_at=excluded.updated_at
            """,
            d,
        )
        self._conn.commit()

    def delete(self, task_id: str) -> bool:
        """Delete a task by id. Returns True if a row was deleted."""
        cur = self._conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        self._conn.commit()
        return cur.rowcount > 0

    # -- read ----------------------------------------------------------------

    def get(self, task_id: str) -> Task | None:
        """Fetch a single task by id, or ``None``."""
        row = self._conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        return Task.from_db_row(dict(row)) if row else None

    def list(
        self,
        *,
        status: Status | None = None,
        priority: Priority | None = None,
        parent_id: str | None = ...,  # type: ignore[assignment]
        tag: str | None = None,
    ) -> list[Task]:
        """List tasks with optional filters.

        ``parent_id`` semantics:
        - omitted / ``...`` → no filter on parent
        - ``None`` → only root tasks (no parent)
        - a string → only children of that parent
        """
        clauses: list[str] = []
        params: list[str] = []

        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if priority is not None:
            clauses.append("priority = ?")
            params.append(priority.value)
        if parent_id is not ...:
            if parent_id is None:
                clauses.append("parent_id IS NULL")
            else:
                clauses.append("parent_id = ?")
                params.append(parent_id)  # type: ignore[arg-type]
        if tag is not None:
            clauses.append("(',' || tags || ',') LIKE ?")
            params.append(f"%,{tag},%")

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM tasks{where} ORDER BY created_at DESC"
        rows = self._conn.execute(sql, params).fetchall()
        return [Task.from_db_row(dict(r)) for r in rows]

    def children(self, parent_id: str) -> list[Task]:
        """Shorthand: list subtasks of a given parent."""
        return self.list(parent_id=parent_id)

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> TaskStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
