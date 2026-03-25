"""Tests for the decompose module (parsing + subtask building, no LLM calls)."""

from __future__ import annotations

import json

from clawrity.agent import build_task
from clawrity.decompose import _build_subtask, _try_parse_subtasks_json
from clawrity.task import Priority, Status

# ── JSON extraction ────────────────────────────────────────────────────────

VALID_JSON = json.dumps(
    {
        "subtasks": [
            {
                "title": "Set up CI pipeline",
                "description": "Configure GitHub Actions",
                "acceptance_criteria": ["Pipeline runs on push"],
                "tags": ["devops"],
                "priority": "high",
            },
            {
                "title": "Write unit tests",
                "description": "Cover core logic with pytest",
                "acceptance_criteria": ["80% coverage"],
                "tags": ["testing"],
                "priority": "medium",
            },
        ]
    }
)


def test_parse_raw_json():
    result = _try_parse_subtasks_json(VALID_JSON)
    assert result is not None
    assert len(result) == 2
    assert result[0]["title"] == "Set up CI pipeline"


def test_parse_fenced_json():
    text = f"Here are the subtasks:\n```json\n{VALID_JSON}\n```\nDone!"
    result = _try_parse_subtasks_json(text)
    assert result is not None
    assert len(result) == 2


def test_parse_embedded_json():
    text = f"Sure! {VALID_JSON} Let me know."
    result = _try_parse_subtasks_json(text)
    assert result is not None
    assert len(result) == 2


def test_parse_no_json():
    assert _try_parse_subtasks_json("What context do you need?") is None


def test_parse_json_no_subtasks_key():
    assert _try_parse_subtasks_json('{"title": "not subtasks"}') is None


def test_parse_empty_subtasks():
    assert _try_parse_subtasks_json('{"subtasks": []}') is None


# ── Subtask building ──────────────────────────────────────────────────────


def test_build_subtask_full():
    data = json.loads(VALID_JSON)["subtasks"][0]
    task = _build_subtask(data, parent_id="parent123")
    assert task.title == "Set up CI pipeline"
    assert task.priority == Priority.HIGH
    assert task.parent_id == "parent123"
    assert task.status == Status.INBOX
    assert "devops" in task.tags


def test_build_subtask_minimal():
    task = _build_subtask({"title": "Do a thing"})
    assert task.title == "Do a thing"
    assert task.priority == Priority.NONE
    assert task.parent_id is None


def test_build_subtask_invalid_priority():
    task = _build_subtask({"title": "x", "priority": "mega"})
    assert task.priority == Priority.NONE


# ── Shared build_task (via agent.py) ──────────────────────────────────────


def test_shared_build_task_as_subtask():
    """build_task from agent.py works as a subtask builder too."""
    data = json.loads(VALID_JSON)["subtasks"][0]
    task = build_task(data, parent_id="p1")
    assert task.title == "Set up CI pipeline"
    assert task.parent_id == "p1"
