"""``clawrity clarify`` — interactive task explicitation agent.

Flow:
1. User provides a vague description (CLI arg or prompt).
2. **Step 1 — Understand**: The agent analyzes the input and asks clarifying
   questions when uncertain (with multiple-choice options).  The user answers
   until the agent signals it has enough context.
3. **Step 2 — Structure**: The agent produces a structured task (shown as panel).
4. **Step 3 — Refine**: User reviews and can iterate with feedback.
5. User confirms → Task saved to the store.
"""

from __future__ import annotations

from rich.panel import Panel
from rich.table import Table

from clawrity.agent import (
    READY_TAG,
    AgentConfig,
    build_task,
    run_agent,
    try_extract_json,
)
from clawrity.config import ClawrityConfig
from clawrity.store import TaskStore
from clawrity.task import Task
from clawrity.ui import console

# ── System prompts ───────────────────────────────────────────────────────

ANALYZE_PROMPT = f"""\
You are Clawrity, an interactive task-explicitation agent.

The user will give you a vague, messy, or incomplete task description. \
Your job is to understand it fully before structuring it.

## How you work
1. Start with a brief summary of what you understand (2-3 sentences).
2. If ANYTHING is ambiguous, unclear, or could be interpreted in multiple ways, \
ask the user **clarifying questions**.  For each question, propose **numbered \
options** when possible so the user can quickly pick one.
3. If the description is already clear enough, skip questions and go to step 4.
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
- Write in first person ("I understand that...", "Could you clarify...").
- Do NOT output JSON — just your analysis and questions in plain text.
"""

STRUCTURE_PROMPT = """\
You are Clawrity, an autonomous task-explicitation agent.

Based on the analysis you just did, produce the final structured task.

## Output
Respond with ONLY a JSON block — no extra text before or after it.

{
  "title": "short imperative task title (< 80 chars)",
  "description": "clear, detailed description including any assumptions",
  "acceptance_criteria": ["concrete verifiable criterion 1", "criterion 2"],
  "tags": ["tag1", "tag2"],
  "priority": "none | low | medium | high | urgent"
}

Do NOT wrap the JSON in markdown code fences — return raw JSON only.
"""

REFINE_PROMPT = """\
You are Clawrity, an autonomous task-explicitation agent.

The user has reviewed your proposed task and is giving feedback. \
Revise the task based on their comments and output the updated JSON \
immediately — do NOT ask questions, just apply the changes.

Respond with ONLY the updated JSON block — no extra text.

{
  "title": "short task title",
  "description": "clear, detailed description",
  "acceptance_criteria": ["criterion 1", "criterion 2"],
  "tags": ["tag1", "tag2"],
  "priority": "none | low | medium | high | urgent"
}
"""


# ── Domain-specific helpers ──────────────────────────────────────────────


def _validate_task_json(obj: dict) -> dict | None:
    """Return *obj* if it looks like a valid task dict, else ``None``."""
    return obj if "title" in obj else None


def _try_parse_task_json(text: str) -> dict | None:
    """Try to extract a task-JSON object from the assistant's reply."""
    return try_extract_json(text, _validate_task_json)


def _build_task(data: dict) -> Task:
    """Build a Task from the validated JSON dict."""
    return build_task(data)


def _build_clarify_results(data: dict) -> list[Task]:
    """Wrap a single parsed task dict into a list."""
    return [build_task(data)]


def _show_task_summary(tasks: list[Task]) -> None:
    """Print a Rich panel with the clarified task."""
    task = tasks[0]
    table = Table(show_header=False, show_lines=False, box=None, padding=(0, 2))
    table.add_column(style="bold cyan")
    table.add_column()

    table.add_row("Title", task.title)
    table.add_row("Priority", task.priority.value)
    table.add_row("Description", task.description)

    if task.acceptance_criteria:
        ac = "\n".join(f"  • {c}" for c in task.acceptance_criteria)
        table.add_row("Acceptance", ac)
    if task.tags:
        table.add_row("Tags", ", ".join(task.tags))

    console.print(Panel(table, title="📋  Clarified Task", border_style="green"))


def _persist_clarify(tasks: list[Task], cfg: ClawrityConfig) -> None:
    """Save the clarified task to the store."""
    task = tasks[0]
    store = TaskStore(cfg.storage.path)
    task.clarify(task.description, task.acceptance_criteria)
    store.save(task)
    console.print(f"[green]✓[/green] Task saved — [bold]{task.id[:8]}[/bold]")


# ── Agent config & entry point ───────────────────────────────────────────

_CLARIFY_AGENT = AgentConfig(
    analyze_prompt=ANALYZE_PROMPT,
    structure_prompt=STRUCTURE_PROMPT,
    refine_prompt=REFINE_PROMPT,
    parse_reply=_try_parse_task_json,
    build_results=_build_clarify_results,
    show_results=_show_task_summary,
    persist_results=_persist_clarify,
    intro_emoji="🔍",
    intro_title="Clarify",
    intro_suffix="structuring the task",
    step1_label="Understanding your request",
    step2_label="Structuring the task",
    structure_user_msg="Now produce the structured JSON task.",
    parse_fail_msg="[yellow]Could not extract a structured task. Try again.[/yellow]",
)


def run_clarify(initial_description: str | None = None) -> Task | None:
    """Run the autonomous clarification agent.

    Returns the saved Task, or None if the user aborts.
    """
    results = run_agent(
        _CLARIFY_AGENT,
        initial_description,
        prompt_label="What do you need to do?",
        empty_msg="[yellow]Nothing to clarify.[/yellow]",
    )
    return results[0] if results else None
