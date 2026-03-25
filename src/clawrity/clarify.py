"""``clawrity clarify`` — conversational task explicitation.

Flow:
1. User provides a vague description (CLI arg or prompt).
2. The LLM asks follow-up questions one at a time.
3. After enough context the LLM produces a structured task summary
   (JSON with title, description, acceptance_criteria, tags, priority).
4. User confirms → Task saved to the store.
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
from clawrity.task import Priority, Task

console = Console()


def _stream_reply(cfg: ClawrityConfig, messages: list[Message]) -> str:
    """Stream the LLM reply with a live thinking indicator."""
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
    status = console.status("[dim]\N{BRAIN} Thinking...[/dim]", spinner="dots")
    status.start()

    try:
        while True:
            try:
                item = q.get(timeout=0.1)
            except queue.Empty:
                if not first_token:
                    elapsed = time.monotonic() - start
                    status.update(f"[dim]\N{BRAIN} Thinking... ({elapsed:.1f}s)[/dim]")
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
                    if not has_thinking:
                        status.stop()
                    else:
                        console.print()
                    console.print(f"[dim]\N{BRAIN} Thought for {elapsed:.1f}s[/dim]")
                    console.print("[dim]Assistant:[/dim] ", end="")
                console.print(item.text, end="", highlight=False)
                chunks.append(item.text)
    finally:
        status.stop()
        thread.join(timeout=5)

    console.print()
    return "".join(chunks).strip()


SYSTEM_PROMPT = """\
You are Clawrity, a task-clarification assistant.

The user will give you a vague task description. Your job is to help them \
turn it into a clear, actionable task through a short conversation.

## Rules
- Ask ONE follow-up question at a time.
- Keep questions short and direct.
- After 2-5 exchanges (when you have enough context), output a final \
structured task summary.
- When you are ready to output the final summary, respond with ONLY a JSON \
block — no extra text before or after it.

## JSON format (strict)
```json
{
  "title": "short task title",
  "description": "clear, detailed description of what needs to be done",
  "acceptance_criteria": ["criterion 1", "criterion 2"],
  "tags": ["tag1", "tag2"],
  "priority": "none | low | medium | high | urgent"
}
```

Do NOT wrap the JSON in markdown code fences — return raw JSON only when you \
are ready to finalize.
"""

_JSON_PATTERN = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)


def _try_parse_task_json(text: str) -> dict | None:
    """Try to extract a task-JSON object from the assistant's reply."""
    # First try: the whole message is JSON.
    try:
        obj = json.loads(text)
        if "title" in obj:
            return obj
    except (json.JSONDecodeError, TypeError):
        pass

    # Second try: extract from a markdown code fence.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if "title" in obj:
                return obj
        except (json.JSONDecodeError, TypeError):
            pass

    # Third try: find the first JSON-ish object.
    match = _JSON_PATTERN.search(text)
    if match:
        try:
            obj = json.loads(match.group())
            if "title" in obj:
                return obj
        except (json.JSONDecodeError, TypeError):
            pass

    return None


def _build_task(data: dict) -> Task:
    """Build a Task from the validated JSON dict."""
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
    )


def _show_task_summary(task: Task) -> None:
    """Print a Rich panel with the clarified task."""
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


def run_clarify(initial_description: str | None = None) -> Task | None:
    """Run the interactive clarification conversation.

    Returns the saved Task, or None if the user aborts.
    """
    cfg = load_config()

    # Get the initial description if not provided.
    if not initial_description:
        initial_description = Prompt.ask("[bold]What do you need to do?[/bold]")
    if not initial_description:
        console.print("[yellow]Nothing to clarify.[/yellow]")
        return None

    console.print(
        Panel(
            f"[bold]{initial_description}[/bold]\n\n"
            "[dim]I'll ask a few questions to clarify this task.\n"
            "Type [bold]/done[/bold] to finish early, [bold]/quit[/bold] to abort.[/dim]",
            title="🔍  Clarify",
            border_style="cyan",
        )
    )

    messages: list[Message] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": initial_description},
    ]

    task_data: dict | None = None

    for _turn in range(10):  # hard cap on conversation length
        # Get assistant reply (streamed live).
        try:
            console.print()
            reply = _stream_reply(cfg, messages)
        except Exception as exc:
            console.print(f"[red]LLM error:[/red] {exc}")
            return None

        messages.append({"role": "assistant", "content": reply})

        # Check if the assistant produced a final summary.
        task_data = _try_parse_task_json(reply)
        if task_data:
            break

        # Get user answer.
        console.print()
        answer = Prompt.ask("[bold cyan]You[/bold cyan]")

        if answer.strip().lower() == "/quit":
            console.print("[yellow]Aborted.[/yellow]")
            return None

        if answer.strip().lower() == "/done":
            # Ask the LLM to produce the summary now.
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "That's enough information. Please produce the final JSON task summary now."
                    ),
                }
            )
            try:
                console.print()
                reply = _stream_reply(cfg, messages)
            except Exception as exc:
                console.print(f"[red]LLM error:[/red] {exc}")
                return None
            messages.append({"role": "assistant", "content": reply})
            task_data = _try_parse_task_json(reply)
            break

        messages.append({"role": "user", "content": answer})

    if not task_data:
        console.print("[yellow]Could not extract a structured task. Try again.[/yellow]")
        return None

    # Build and show the task.
    task = _build_task(task_data)
    console.print()
    _show_task_summary(task)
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
            console.print()
            reply = _stream_reply(cfg, messages)
        except Exception as exc:
            console.print(f"[red]LLM error:[/red] {exc}")
            return None
        messages.append({"role": "assistant", "content": reply})

        revised = _try_parse_task_json(reply)
        if revised:
            task_data = revised
            task = _build_task(task_data)
            console.print()
            _show_task_summary(task)
            console.print()
        else:
            console.print()

    # Persist.
    store = TaskStore(cfg.storage.path)
    task.clarify(task.description, task.acceptance_criteria)
    store.save(task)

    console.print(f"[green]✓[/green] Task saved — [bold]{task.id[:8]}[/bold]")
    return task
