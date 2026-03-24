"""Tests for the Task model and TaskStore."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from clawrity.store import TaskStore
from clawrity.task import Priority, Status, Task


# ── Task model ──────────────────────────────────────────────────────────────


class TestTask:
    def test_defaults(self) -> None:
        t = Task(title="Buy milk")
        assert t.title == "Buy milk"
        assert t.status is Status.INBOX
        assert t.priority is Priority.NONE
        assert t.description == ""
        assert t.acceptance_criteria == []
        assert t.parent_id is None
        assert len(t.id) == 32  # uuid4 hex

    def test_clarify_transitions(self) -> None:
        t = Task(title="Quarterly review")
        t.clarify("Prepare slides for Q2", ["Slides cover revenue", "Max 10 slides"])
        assert t.status is Status.CLARIFIED
        assert t.description == "Prepare slides for Q2"
        assert len(t.acceptance_criteria) == 2

    def test_lifecycle(self) -> None:
        t = Task(title="Deploy v2")
        t.clarify("Ship the release", ["CI green"])
        t.start()
        assert t.status is Status.IN_PROGRESS
        t.complete()
        assert t.status is Status.DONE

    def test_drop(self) -> None:
        t = Task(title="Won't do")
        t.drop()
        assert t.status is Status.DROPPED

    def test_model_dump_json_roundtrip(self) -> None:
        t = Task(
            title="Test roundtrip",
            description="desc",
            priority=Priority.HIGH,
            acceptance_criteria=["a", "b"],
            tags=["work", "urgent"],
            due_date=datetime(2026, 6, 1, tzinfo=timezone.utc),
        )
        json_str = t.model_dump_json()
        t2 = Task.model_validate_json(json_str)
        assert t2.title == t.title
        assert t2.priority is Priority.HIGH
        assert t2.acceptance_criteria == ["a", "b"]
        assert t2.tags == ["work", "urgent"]
        assert t2.due_date == t.due_date

    def test_db_roundtrip(self) -> None:
        t = Task(
            title="DB roundtrip",
            description="desc",
            priority=Priority.HIGH,
            acceptance_criteria=["a", "b"],
            tags=["work", "urgent"],
            due_date=datetime(2026, 6, 1, tzinfo=timezone.utc),
        )
        d = t.to_db_dict()
        t2 = Task.from_db_row(d)
        assert t2.title == t.title
        assert t2.priority is Priority.HIGH
        assert t2.acceptance_criteria == ["a", "b"]
        assert t2.tags == ["work", "urgent"]
        assert t2.due_date == t.due_date

    def test_roundtrip_empty_lists(self) -> None:
        t = Task(title="Minimal")
        d = t.to_db_dict()
        t2 = Task.from_db_row(d)
        assert t2.acceptance_criteria == []
        assert t2.tags == []


# ── TaskStore ───────────────────────────────────────────────────────────────


@pytest.fixture()
def store(tmp_path) -> TaskStore:
    """Yield a TaskStore backed by a temp database."""
    with TaskStore(db_path=tmp_path / "test.db") as s:
        yield s


class TestTaskStore:
    def test_save_and_get(self, store: TaskStore) -> None:
        t = Task(title="Save me")
        store.save(t)
        loaded = store.get(t.id)
        assert loaded is not None
        assert loaded.title == "Save me"
        assert loaded.id == t.id

    def test_get_missing(self, store: TaskStore) -> None:
        assert store.get("nonexistent") is None

    def test_upsert(self, store: TaskStore) -> None:
        t = Task(title="Version 1")
        store.save(t)
        t.title = "Version 2"
        t.touch()
        store.save(t)
        loaded = store.get(t.id)
        assert loaded is not None
        assert loaded.title == "Version 2"

    def test_delete(self, store: TaskStore) -> None:
        t = Task(title="Delete me")
        store.save(t)
        assert store.delete(t.id) is True
        assert store.get(t.id) is None

    def test_delete_missing(self, store: TaskStore) -> None:
        assert store.delete("nope") is False

    def test_list_all(self, store: TaskStore) -> None:
        store.save(Task(title="A"))
        store.save(Task(title="B"))
        assert len(store.list()) == 2

    def test_list_filter_status(self, store: TaskStore) -> None:
        t1 = Task(title="Inbox task")
        t2 = Task(title="Done task")
        t2.complete()
        store.save(t1)
        store.save(t2)
        inbox = store.list(status=Status.INBOX)
        done = store.list(status=Status.DONE)
        assert len(inbox) == 1
        assert len(done) == 1
        assert inbox[0].title == "Inbox task"

    def test_list_filter_priority(self, store: TaskStore) -> None:
        t1 = Task(title="Low", priority=Priority.LOW)
        t2 = Task(title="High", priority=Priority.HIGH)
        store.save(t1)
        store.save(t2)
        high = store.list(priority=Priority.HIGH)
        assert len(high) == 1
        assert high[0].title == "High"

    def test_list_root_only(self, store: TaskStore) -> None:
        parent = Task(title="Parent")
        child = Task(title="Child", parent_id=parent.id)
        store.save(parent)
        store.save(child)
        roots = store.list(parent_id=None)
        assert len(roots) == 1
        assert roots[0].title == "Parent"

    def test_children(self, store: TaskStore) -> None:
        parent = Task(title="Parent")
        c1 = Task(title="Sub 1", parent_id=parent.id)
        c2 = Task(title="Sub 2", parent_id=parent.id)
        store.save(parent)
        store.save(c1)
        store.save(c2)
        kids = store.children(parent.id)
        assert len(kids) == 2

    def test_list_filter_tag(self, store: TaskStore) -> None:
        t1 = Task(title="Work", tags=["work", "urgent"])
        t2 = Task(title="Personal", tags=["personal"])
        store.save(t1)
        store.save(t2)
        work = store.list(tag="work")
        assert len(work) == 1
        assert work[0].title == "Work"
