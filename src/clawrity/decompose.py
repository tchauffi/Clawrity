"""``clawrity decompose`` — interactive task decomposition.

Flow:
1. User picks an existing task (by id prefix) OR provides a free-text description.
2. **Step 1 — Understand**: The agent analyzes the task and asks clarifying
   questions when uncertain (with multiple-choice options).
3. **Step 2 — Decompose**: The agent produces structured subtasks (shown as table).
4. **Step 3 — Refine**: User reviews and can iterate with feedback.
5. On confirm → subtasks saved with ``parent_id`` pointing to the original.
"""

from __future__ import annotations

from rich.prompt import Prompt
from rich.table import Table

from clawrity.agent import (
    READY_TAG,
    AgentConfig,
    build_task,
    run_agent,
    try_extract_json,
)
from clawrity.config import ClawrityConfig, load_config
from clawrity.store import TaskStore
from clawrity.task import Priority, Status, Task
from clawrity.ui import console

# ── System prompts ───────────────────────────────────────────────────────

ANALYZE_PROMPT = f"""\
You are Clawrity, an interactive task-decomposition agent.

The user will give you a task to break into subtasks. Your job is to fully \
understand it before decomposing.

## How you work
1. Start with a brief summary of what you understand (2-3 sentences).
2. If ANYTHING is ambiguous — scope, granularity, dependencies, tech choices, \
or priorities — ask the user **clarifying questions**.  For each question, \
propose **numbered options** when possible so the user can quickly pick one.
3. If the task is already clear enough, skip questions and go to step 4.
4. When — and ONLY when — you have enough context to proceed, end your \
message with the exact tag {READY_TAG} on its own line.

## CRITICAL rule about {READY_TAG}
- If you ask questions, do NOT include {READY_TAG} in the same message. \
You MUST wait for the user to answer first.
- Only output {READY_TAG} in a message that contains NO questions — either \
because the input was already clear, or because the user has answered all \
your previous questions and you now have full clarity.

## Other rules
- Do NOT make assumptions silently — ask instead.
- Keep questions concise (max 3-5 questions per round).
- Always offer numbered options when there are common interpretations, e.g.:
  1) Option A
  2) Option B
  3) Something else (please specify)
- Write in first person ("I see that...", "Could you clarify...").
- Do NOT output JSON — just your analysis and questions in plain text.
"""

STRUCTURE_PROMPT = """\
You are Clawrity, an autonomous task-decomposition agent.

Based on the analysis you just did, produce the final list of subtasks.

## Guidelines
- Propose 2-7 subtasks.
- Each subtask should be independently actionable.
- Keep subtask titles short (< 80 chars), imperative.
- Descriptions should be detailed enough to start working without further context.
- Assign priority based on dependency order and impact.

## Output
Respond with ONLY a JSON block — no extra text before or after it.

{
  "subtasks": [
    {
      "title": "short subtask title",
      "description": "what needs to be done",
      "acceptance_criteria": ["criterion 1"],
      "tags": ["tag"],
      "priority": "none | low | medium | high | urgent"
    }
  ]
}

Do NOT wrap the JSON in markdown code fences — return raw JSON only.
"""

REFINE_PROMPT = """\
You are Clawrity, an autonomous task-decomposition agent.

The user has reviewed your proposed subtasks and is giving feedback. \
Revise the subtask list based on their comments and output the updated JSON \
immediately — do NOT ask questions, just apply the changes.

Respond with ONLY the updated JSON block — no extra text.

{
  "subtasks": [
    {
      "title": "short subtask title",
      "description": "what needs to be done",
      "acceptance_criteria": ["criterion 1"],
      "tags": ["tag"],
      "priority": "none | low | medium | high | urgent"
    }
  ]
}
"""


# ── Domain-specific helpers ──────────────────────────────────────────────

# Module-level state set by run_decompose and read by callbacks.
_parent_id: str | None = None
_parent_task: Task | None = None


def _validate_subtasks_json(obj: dict) -> list[dict] | None:
    """Return the subtask list if *obj* contains valid subtask data."""
    subs = obj.get("subtasks")
    if isinstance(subs, list) and subs and "title" in subs[0]:
        return subs
    return None


def _try_parse_subtasks_json(text: str) -> list[dict] | None:
    """Try to extract a subtasks JSON array from the assistant's reply."""
    return try_extract_json(text, _validate_subtasks_json)


def _build_subtask(data: dict, parent_id: str | None = None) -> Task:
    """Build a Task from a subtask dict."""
    return build_task(data, parent_id=parent_id)


def _build_decompose_results(data: list[dict]) -> list[Task]:
    """Convert parsed subtask dicts into Task objects."""
    return [build_task(sd, parent_id=_parent_id) for sd in data]


def _show_subtasks(subtasks: list[Task]) -> None:
    """Print the proposed subtasks."""
    table = Table(title="Proposed Subtasks", show_lines=True)
    table.add_column("#", style="bold cyan", width=4)
    table.add_column("Title", style="bold")
    table.add_column("Priority", width=8)
    table.add_column("Description")

    for i, st in enumerate(subtasks, 1):
        table.add_row(str(i), st.title, st.priority.value, st.description)

    console.print(table)


def _persist_decompose(tasks: list[Task], cfg: ClawrityConfig) -> None:
    """Save all subtasks to the store."""
    store = TaskStore(cfg.storage.path)
    for st in tasks:
        store.save(st)
    console.print(
        f"[green]✓[/green] {len(tasks)} subtasks saved"
        + (f" under [bold]{_parent_task.title}[/bold]" if _parent_task else "")
    )


def _format_task_context(task: Task) -> str:
    """Format a task into a text block for the LLM prompt."""
    lines = [f"Title: {task.title}"]
    if task.description:
        lines.append(f"Description: {task.description}")
    if task.acceptance_criteria:
        lines.append("Acceptance criteria:")
        for ac in task.acceptance_criteria:
            lines.append(f"  - {ac}")
    if task.tags:
        lines.append(f"Tags: {', '.join(task.tags)}")
    if task.priority != Priority.NONE:
        lines.append(f"Priority: {task.priority.value}")
    return "\n".join(lines)


def _pick_task(store: TaskStore) -> Task | None:
    """Let the user pick a task by id prefix or list number."""
    tasks = store.list(status=Status.CLARIFIED)
    # Also include INBOX tasks — user might want to decompose before full clarify.
    tasks.extend(store.list(status=Status.INBOX))

    if not tasks:
        return None

    table = Table(title="Decomposable Tasks", show_lines=False)
    table.add_column("#", style="bold cyan", width=4)
    table.add_column("ID", style="dim", width=10)
    table.add_column("Status", width=10)
    table.add_column("Title")

    for i, t in enumerate(tasks, 1):
        table.add_row(str(i), t.id[:8], t.status.value, t.title)

    console.print(table)
    choice = Prompt.ask(
        "\nPick a task number (or type an id prefix)",
        default="1",
    )

    # Try as a number first.
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(tasks):
            return tasks[idx]
    except ValueError:
        pass

    # Try as an id prefix.
    matches = [t for t in tasks if t.id.startswith(choice)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        console.print(f"[yellow]Ambiguous prefix — {len(matches)} matches.[/yellow]")
    else:
        console.print("[yellow]No matching task found.[/yellow]")
    return None


# ── Agent config & entry point ───────────────────────────────────────────

_DECOMPOSE_AGENT = AgentConfig(
    analyze_prompt=ANALYZE_PROMPT,
    structure_prompt=STRUCTURE_PROMPT,
    refine_prompt=REFINE_PROMPT,
    parse_reply=_try_parse_subtasks_json,
    build_results=_build_decompose_results,
    show_results=_show_subtasks,
    persist_results=_persist_decompose,
    intro_emoji="🧩",
    intro_title="Decompose",
    intro_suffix="decomposing",
    step1_label="Understanding the task",
    step2_label="Structuring subtasks",
    structure_user_msg="Now produce the structured JSON subtask list.",
    parse_fail_msg="[yellow]Could not extract subtasks. Try again.[/yellow]",
    prepare_description=lambda d: f"Please decompose this task:\n\n{d}",
)


def run_decompose(description: str | None = None) -> list[Task] | None:
    """Run the autonomous decomposition agent.

    Returns the saved subtasks, or None if the user aborts.
    """
    global _parent_id, _parent_task

    _parent_task = None
    _parent_id = None

    if not description:
        cfg = load_config()
        store = TaskStore(cfg.storage.path)
        _parent_task = _pick_task(store)
        if _parent_task:
            description = _format_task_context(_parent_task)
            _parent_id = _parent_task.id

    if not description:
        # No parent picked — let run_agent prompt the user.
        pass

    results = run_agent(
        _DECOMPOSE_AGENT,
        description,
        prompt_label="Describe the task to decompose",
        empty_msg="[yellow]Nothing to decompose.[/yellow]",
    )

    # If the user described a task free-hand (no parent picked) but we got
    # description from run_agent's own prompt, _parent_id stays None — which
    # is the correct behaviour.

    return results
