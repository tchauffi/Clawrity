"""Task domain model for Clawrity.

A Task is the central object: it captures what needs to be done, why, and how
to know it is done.  Tasks form a tree — any task can have subtasks via
``parent_id``.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return uuid.uuid4().hex


class Status(str, enum.Enum):
    """Lifecycle states a task moves through."""

    INBOX = "inbox"  # just captured, not yet clarified
    CLARIFIED = "clarified"  # explicitation done, ready to work
    IN_PROGRESS = "in_progress"
    DONE = "done"
    DROPPED = "dropped"


class Priority(str, enum.Enum):
    """Simple priority levels (can be refined by frameworks later)."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class Task(BaseModel):
    """A single task managed by Clawrity."""

    id: str = Field(default_factory=_new_id)
    title: str
    description: str = ""
    status: Status = Status.INBOX
    priority: Priority = Priority.NONE
    acceptance_criteria: list[str] = Field(default_factory=list)
    parent_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    due_date: datetime | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)

    # -- helpers -------------------------------------------------------------

    def touch(self) -> None:
        """Bump ``updated_at`` to now."""
        self.updated_at = _utcnow()

    def clarify(self, description: str, acceptance_criteria: list[str]) -> None:
        """Transition from INBOX → CLARIFIED with explicitation results."""
        self.description = description
        self.acceptance_criteria = acceptance_criteria
        self.status = Status.CLARIFIED
        self.touch()

    def start(self) -> None:
        self.status = Status.IN_PROGRESS
        self.touch()

    def complete(self) -> None:
        self.status = Status.DONE
        self.touch()

    def drop(self) -> None:
        self.status = Status.DROPPED
        self.touch()

    # -- serialisation -------------------------------------------------------

    def to_db_dict(self) -> dict:
        """Flat dict suitable for SQLite storage (lists joined as strings)."""
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "status": self.status.value,
            "priority": self.priority.value,
            "acceptance_criteria": "\n".join(self.acceptance_criteria),
            "parent_id": self.parent_id,
            "tags": ",".join(self.tags),
            "due_date": self.due_date.isoformat() if self.due_date else None,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    @classmethod
    def from_db_row(cls, data: dict) -> Task:
        """Reconstruct a Task from a flat DB row dict."""
        ac_raw = data.get("acceptance_criteria", "")
        tags_raw = data.get("tags", "")
        due_raw = data.get("due_date")
        return cls(
            id=data["id"],
            title=data["title"],
            description=data.get("description", ""),
            status=data.get("status", "inbox"),
            priority=data.get("priority", "none"),
            acceptance_criteria=ac_raw.split("\n") if ac_raw else [],
            parent_id=data.get("parent_id"),
            tags=tags_raw.split(",") if tags_raw else [],
            due_date=datetime.fromisoformat(due_raw) if due_raw else None,
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
        )
