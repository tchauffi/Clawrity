"""``clawrity decompose`` — break a task into subtasks.

Flow:
1. User picks an existing task (by id prefix) OR provides a free-text description.
2. The LLM proposes a list of subtasks as JSON.
3. User can discuss / refine interactively.
4. On confirm → subtasks saved with ``parent_id`` pointing to the original.
"""

from __future__ import annotations

import json
import queue
import re
import threading
import time

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from clawrity.config import ClawrityConfig, load_config
from clawrity.llm import Message, chat_stream
from clawrity.store import TaskStore
from clawrity.task import Priority, Status, Task

console = Console()


def _stream_reply(
    cfg: ClawrityConfig,
    messages: list[Message],
    *,
    quiet: bool = False,
) -> str:
    """Stream the LLM reply with a live thinking indicator.

    When *quiet* is True the content tokens are collected silently behind a
    spinner instead of being printed — useful when we expect structured JSON
    output (e.g. the subtask list) that will be displayed as a table instead.
    Thinking tokens are still shown even in quiet mode.
    """
    q: queue.Queue = queue.Queue()

    def _produce() -> None:
        try:
            for chunk in chat_stream(cfg, messages):
                q.put(chunk)
        except Exception as exc:
            q.put(exc)
        finally:
            q.put(None)

    thread = threading.Thread(target=_produce, daemon=True)
    thread.start()

    start = time.monotonic()
    chunks: list[str] = []
    first_token = False
    first_content = False
    has_thinking = False
    label = "Generating" if quiet else "Thinking"
    status = console.status(f"[dim]\N{BRAIN} {label}...[/dim]", spinner="dots")
    status.start()

    try:
        while True:
            try:
                item = q.get(timeout=0.1)
            except queue.Empty:
                elapsed = time.monotonic() - start
                if not first_token:
                    status.update(f"[dim]\N{BRAIN} {label}... ({elapsed:.1f}s)[/dim]")
                elif quiet and first_content:
                    status.update(f"[dim]\N{BRAIN} Generating... ({elapsed:.1f}s)[/dim]")
                continue

            if item is None:
                break
            if isinstance(item, Exception):
                raise item

            if not first_token:
                first_token = True

            if item.type == "thinking":
                if not has_thinking:
                    has_thinking = True
                    status.stop()
                    console.print("[dim italic]\N{BRAIN} Thinking:[/dim italic]")
                console.print(item.text, end="", highlight=False, style="dim italic")
            elif item.type == "content":
                if not first_content:
                    first_content = True
                    elapsed = time.monotonic() - start
                    if has_thinking:
                        console.print()
                        console.print(f"[dim]\N{BRAIN} Thought for {elapsed:.1f}s[/dim]")
                    if quiet:
                        # Re-engage spinner for content collection.
                        if not has_thinking:
                            status.update(f"[dim]\N{BRAIN} Generating... ({elapsed:.1f}s)[/dim]")
                        else:
                            status.start()
                            status.update("[dim]\N{BRAIN} Generating...[/dim]")
                    else:
                        status.stop()
                        console.print(f"[dim]\N{BRAIN} Thought for {elapsed:.1f}s[/dim]")
                        console.print("[dim]Assistant:[/dim] ", end="")
                if not quiet:
                    console.print(item.text, end="", highlight=False)
                chunks.append(item.text)
    finally:
        status.stop()
        thread.join(timeout=5)

    if not quiet:
        console.print()
    return "".join(chunks).strip()


SYSTEM_PROMPT = """\
You are Clawrity, a task-decomposition assistant.

The user will give you a task (possibly with a description and acceptance \
criteria). Your job is to break it down into small, concrete subtasks.

## Rules
- Propose 2-7 subtasks.
- Each subtask should be independently actionable.
- Keep subtask titles short (< 80 chars).
- You may ask ONE clarifying question first if the task is too vague, but \
prefer to propose subtasks directly when you have enough context.
- When you output the subtask list, respond with ONLY a JSON block — no extra \
text before or after it.

## JSON format (strict)
```json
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
```

Do NOT wrap the JSON in markdown code fences — return raw JSON only when you \
are ready to finalize.
"""

_JSON_PATTERN = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


def _try_parse_subtasks_json(text: str) -> list[dict] | None:
    """Try to extract a subtasks JSON array from the assistant's reply."""

    def _extract(obj: dict) -> list[dict] | None:
        subs = obj.get("subtasks")
        if isinstance(subs, list) and subs and "title" in subs[0]:
            return subs
        return None

    # First try: whole message is JSON.
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return _extract(obj)
    except (json.JSONDecodeError, TypeError):
        pass

    # Second try: fenced code block.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if isinstance(obj, dict):
                return _extract(obj)
        except (json.JSONDecodeError, TypeError):
            pass

    # Third try: find a JSON object with "subtasks" key.
    for match in _JSON_PATTERN.finditer(text):
        try:
            obj = json.loads(match.group())
            if isinstance(obj, dict):
                result = _extract(obj)
                if result:
                    return result
        except (json.JSONDecodeError, TypeError):
            continue

    return None


def _build_subtask(data: dict, parent_id: str | None = None) -> Task:
    """Build a Task from a subtask dict."""
    priority_raw = data.get("priority", "none")
    try:
        priority = Priority(priority_raw)
    except ValueError:
        priority = Priority.NONE

    return Task(
        title=data["title"],
        description=data.get("description", ""),
        acceptance_criteria=data.get("acceptance_criteria", []),
        tags=data.get("tags", []),
        priority=priority,
        parent_id=parent_id,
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


def run_decompose(description: str | None = None) -> list[Task] | None:
    """Run the interactive decomposition session.

    Returns the saved subtasks, or None if the user aborts.
    """
    cfg = load_config()
    store = TaskStore(cfg.storage.path)

    parent_task: Task | None = None

    if not description:
        # Try to pick an existing task.
        parent_task = _pick_task(store)
        if parent_task:
            description = _format_task_context(parent_task)
            console.print(
                Panel(
                    f"[bold]{parent_task.title}[/bold]\n\n"
                    "[dim]I'll break this task into subtasks.\n"
                    "Type [bold]/done[/bold] to finish early, "
                    "[bold]/quit[/bold] to abort.[/dim]",
                    title="🧩  Decompose",
                    border_style="cyan",
                )
            )
        else:
            description = Prompt.ask("[bold]Describe the task to decompose[/bold]")

    if not description:
        console.print("[yellow]Nothing to decompose.[/yellow]")
        return None

    if not parent_task:
        console.print(
            Panel(
                f"[bold]{description}[/bold]\n\n"
                "[dim]I'll break this into subtasks.\n"
                "Type [bold]/done[/bold] to finish early, "
                "[bold]/quit[/bold] to abort.[/dim]",
                title="🧩  Decompose",
                border_style="cyan",
            )
        )

    messages: list[Message] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Please decompose this task:\n\n{description}"},
    ]

    subtask_data: list[dict] | None = None

    for _turn in range(10):
        try:
            reply = _stream_reply(cfg, messages, quiet=True)
        except Exception as exc:
            console.print(f"[red]LLM error:[/red] {exc}")
            return None

        messages.append({"role": "assistant", "content": reply})

        # Check if the assistant produced subtasks.
        subtask_data = _try_parse_subtasks_json(reply)
        if subtask_data:
            break

        # Not JSON — show the text that was collected silently.
        console.print(f"[dim]Assistant:[/dim] {reply}")
        console.print()
        answer = Prompt.ask("[bold cyan]You[/bold cyan]")

        if answer.strip().lower() == "/quit":
            console.print("[yellow]Aborted.[/yellow]")
            return None

        if answer.strip().lower() == "/done":
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "That's enough context. Please produce the final JSON subtasks list now."
                    ),
                }
            )
            try:
                reply = _stream_reply(cfg, messages, quiet=True)
            except Exception as exc:
                console.print(f"[red]LLM error:[/red] {exc}")
                return None
            messages.append({"role": "assistant", "content": reply})
            subtask_data = _try_parse_subtasks_json(reply)
            break

        messages.append({"role": "user", "content": answer})

    if not subtask_data:
        console.print("[yellow]Could not extract subtasks. Try again.[/yellow]")
        return None

    # Build subtask objects.
    parent_id = parent_task.id if parent_task else None
    subtasks = [_build_subtask(sd, parent_id=parent_id) for sd in subtask_data]

    # Show and confirm.
    console.print()
    _show_subtasks(subtasks)
    console.print()

    # Refinement loop — user can chat to tweak, /save to persist, /quit to abort.
    for _refine in range(10):
        answer = Prompt.ask(
            "[bold cyan]You[/bold cyan] "
            "[dim](/save to persist, /quit to discard, or type feedback)[/dim]"
        )
        cmd = answer.strip().lower()

        if cmd in ("/save", "/yes", "/ok"):
            break
        if cmd in ("/quit", "/no"):
            console.print("[yellow]Discarded.[/yellow]")
            return None

        # Send feedback to the LLM to revise.
        messages.append({"role": "user", "content": answer})
        try:
            reply = _stream_reply(cfg, messages, quiet=True)
        except Exception as exc:
            console.print(f"[red]LLM error:[/red] {exc}")
            return None
        messages.append({"role": "assistant", "content": reply})

        revised = _try_parse_subtasks_json(reply)
        if revised:
            subtask_data = revised
            subtasks = [_build_subtask(sd, parent_id=parent_id) for sd in subtask_data]
            console.print()
            _show_subtasks(subtasks)
            console.print()
        else:
            # LLM responded with text — show what was collected.
            console.print(f"[dim]Assistant:[/dim] {reply}")
            console.print()

    # Persist.
    for st in subtasks:
        store.save(st)

    console.print(
        f"[green]✓[/green] {len(subtasks)} subtasks saved"
        + (f" under [bold]{parent_task.title}[/bold]" if parent_task else "")
    )
    return subtasks
