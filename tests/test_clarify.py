"""Tests for the clarify module (parsing + task building, no LLM calls)."""

from __future__ import annotations

import json

from clawrity.agent import build_task, try_extract_json
from clawrity.clarify import _build_task, _try_parse_task_json
from clawrity.task import Priority, Status

# ── JSON extraction ────────────────────────────────────────────────────────

VALID_JSON = json.dumps(
    {
        "title": "Fix login bug",
        "description": "The login page crashes on empty password",
        "acceptance_criteria": ["Handles empty password", "Shows error message"],
        "tags": ["bug", "auth"],
        "priority": "high",
    }
)


def test_parse_raw_json():
    result = _try_parse_task_json(VALID_JSON)
    assert result is not None
    assert result["title"] == "Fix login bug"


def test_parse_fenced_json():
    text = f"Here is the task:\n```json\n{VALID_JSON}\n```\nDone!"
    result = _try_parse_task_json(text)
    assert result is not None
    assert result["title"] == "Fix login bug"


def test_parse_embedded_json():
    text = f"Sure! {VALID_JSON} Let me know if that works."
    result = _try_parse_task_json(text)
    assert result is not None
    assert result["title"] == "Fix login bug"


def test_parse_no_json():
    assert _try_parse_task_json("Just a normal question?") is None


def test_parse_json_without_title():
    assert _try_parse_task_json('{"foo": "bar"}') is None


# ── Task building ──────────────────────────────────────────────────────────


def test_build_task_full():
    data = json.loads(VALID_JSON)
    task = _build_task(data)
    assert task.title == "Fix login bug"
    assert task.priority == Priority.HIGH
    assert len(task.acceptance_criteria) == 2
    assert "bug" in task.tags
    assert task.status == Status.INBOX  # not yet clarified


def test_build_task_minimal():
    task = _build_task({"title": "Do something"})
    assert task.title == "Do something"
    assert task.priority == Priority.NONE
    assert task.acceptance_criteria == []
    assert task.tags == []


def test_build_task_invalid_priority_falls_back():
    task = _build_task({"title": "x", "priority": "super-duper"})
    assert task.priority == Priority.NONE


# ── Shared agent helpers (via agent.py) ────────────────────────────────────


def test_shared_build_task():
    """build_task from agent.py produces identical results."""
    data = json.loads(VALID_JSON)
    task = build_task(data)
    assert task.title == "Fix login bug"
    assert task.priority == Priority.HIGH
    assert task.parent_id is None


def test_shared_build_task_with_parent():
    task = build_task({"title": "Sub"}, parent_id="abc123")
    assert task.parent_id == "abc123"


def test_try_extract_json_with_validator():
    """try_extract_json delegates to the validator correctly."""
    result = try_extract_json(VALID_JSON, lambda obj: obj if "title" in obj else None)
    assert result is not None
    assert result["title"] == "Fix login bug"


def test_try_extract_json_validator_rejects():
    result = try_extract_json('{"foo": 1}', lambda obj: obj if "title" in obj else None)
    assert result is None
