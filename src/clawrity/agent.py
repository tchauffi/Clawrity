"""Shared agent engine for Clawrity conversational commands.

Every Clawrity agent (clarify, decompose, …) follows the same 3-step loop:

1. **Understand** — analyse the user's input, ask clarifying questions.
2. **Structure** — produce structured JSON output.
3. **Refine** — let the user iterate on the result before persisting.

This module captures that pattern so command modules only need to supply
domain-specific prompts, parsers, and display logic.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from rich.prompt import Prompt

from clawrity.config import ClawrityConfig, load_config
from clawrity.llm import Message, compress_messages
from clawrity.task import Priority, Task
from clawrity.ui import console, step_header, stream_reply

# ── Shared constants ─────────────────────────────────────────────────────

READY_TAG = "[READY]"
"""Sentinel tag the LLM emits when it has enough context to proceed."""

JSON_PATTERN = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)
"""Regex that matches a JSON-ish object (up to one level of nesting)."""

QUESTION_PATTERN = re.compile(r"\d\)\ |\?")
"""Heuristic to detect whether the LLM is asking follow-up questions."""


# ── JSON extraction helpers ──────────────────────────────────────────────


def try_extract_json(
    text: str,
    validate: Callable[[dict], Any | None],
) -> Any | None:
    """Try to extract a JSON object from *text* using a 3-tier strategy.

    1. Parse the whole message as JSON.
    2. Extract from a markdown code fence.
    3. Find the first regex-matched JSON object.

    For each candidate, *validate(obj)* is called.  Return the first
    non-``None`` result, or ``None`` if nothing matches.
    """
    # First try: the whole message is JSON.
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            result = validate(obj)
            if result is not None:
                return result
    except (json.JSONDecodeError, TypeError):
        pass

    # Second try: extract from a markdown code fence.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if isinstance(obj, dict):
                result = validate(obj)
                if result is not None:
                    return result
        except (json.JSONDecodeError, TypeError):
            pass

    # Third try: find the first JSON-ish object via regex.
    for match in JSON_PATTERN.finditer(text):
        try:
            obj = json.loads(match.group())
            if isinstance(obj, dict):
                result = validate(obj)
                if result is not None:
                    return result
        except (json.JSONDecodeError, TypeError):
            continue

    return None


# ── Task building helper ─────────────────────────────────────────────────


def build_task(data: dict, *, parent_id: str | None = None) -> Task:
    """Build a :class:`Task` from a validated JSON dict.

    Handles priority parsing with a safe fallback to ``Priority.NONE``.
    """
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


# ── Agent configuration ─────────────────────────────────────────────────


@dataclass(frozen=True)
class AgentConfig:
    """Everything that varies between agent modes.

    Command modules (e.g. ``clarify``, ``decompose``) create one of these
    and hand it to :func:`run_agent`.
    """

    # -- Prompts --------------------------------------------------------------
    analyze_prompt: str
    """System prompt for Step 1 (understand / ask questions)."""

    structure_prompt: str
    """System prompt for Step 2 (produce structured JSON)."""

    refine_prompt: str
    """System prompt for Step 3 (revise based on feedback)."""

    # -- Domain callbacks -----------------------------------------------------
    parse_reply: Callable[[str], Any | None]
    """Extract structured data from the LLM's JSON reply.

    Returns parsed data (e.g. a ``dict`` or ``list[dict]``) or ``None``.
    """

    build_results: Callable[[Any], list[Task]]
    """Convert the parsed data into a list of :class:`Task` objects."""

    show_results: Callable[[list[Task]], None]
    """Display the structured results to the user (Rich panel / table)."""

    persist_results: Callable[[list[Task], ClawrityConfig], None]
    """Save the final results to persistent storage."""

    # -- Labels ---------------------------------------------------------------
    intro_emoji: str = "🔍"
    intro_title: str = "Agent"
    intro_suffix: str = "structuring"
    """Verb shown in the intro panel (e.g. "structuring", "decomposing")."""

    step1_label: str = "Understanding your request"
    step2_label: str = "Structuring the result"
    structure_user_msg: str = "Now produce the structured JSON."
    parse_fail_msg: str = "[yellow]Could not extract structured data. Try again.[/yellow]"

    # -- Optional pre-processing ----------------------------------------------
    prepare_description: Callable[[str], str] = field(default_factory=lambda: lambda d: d)
    """Transform the raw description before sending to the LLM (Step 1)."""


# ── Agent loop ───────────────────────────────────────────────────────────


def _safe_stream(
    cfg: ClawrityConfig,
    messages: list[Message],
    *,
    quiet: bool = False,
) -> str:
    """Compress context if needed, then stream the LLM reply.

    Modifies *messages* **in place** if compression occurs so that
    subsequent appends stay within budget.
    """
    compressed = compress_messages(cfg, messages)
    if compressed is not messages:
        # Replace the list contents in place so the caller's reference
        # stays up-to-date.
        messages[:] = compressed
    return stream_reply(cfg, messages, quiet=quiet)


def run_agent(
    agent: AgentConfig,
    description: str | None = None,
    *,
    prompt_label: str = "What do you need to do?",
    empty_msg: str = "[yellow]Nothing to do.[/yellow]",
) -> list[Task] | None:
    """Run the generic 3-step conversational agent loop.

    Returns the list of persisted tasks, or ``None`` if the user aborts.
    """
    cfg = load_config()

    # Get the initial description if not provided.
    if not description:
        description = Prompt.ask(f"[bold]{prompt_label}[/bold]")
    if not description:
        console.print(empty_msg)
        return None

    console.print(
        _intro_panel(agent, description),
    )

    # ── Step 1: Understand (clarification loop) ──────────────────────────
    step_header(1, agent.step1_label)

    user_content = agent.prepare_description(description)
    messages: list[Message] = [
        {"role": "system", "content": agent.analyze_prompt},
        {"role": "user", "content": user_content},
    ]

    for _round in range(10):
        try:
            analysis = _safe_stream(cfg, messages)
        except Exception as exc:
            console.print(f"[red]LLM error:[/red] {exc}")
            return None

        messages.append({"role": "assistant", "content": analysis})

        # Guard: if the LLM slipped [READY] alongside questions, ignore it.
        has_questions = QUESTION_PATTERN.search(analysis.replace(READY_TAG, ""))
        if READY_TAG in analysis and not has_questions:
            break

        # Agent asked questions — get user answers.
        console.print()
        answer = Prompt.ask(
            "[bold cyan]You[/bold cyan] [dim](answer the questions above, or /quit to cancel)[/dim]"
        )
        if answer.strip().lower() in ("/quit", "/no"):
            console.print("[yellow]Discarded.[/yellow]")
            return None

        messages.append({"role": "user", "content": answer})

    # ── Step 2: Structure ────────────────────────────────────────────────
    step_header(2, agent.step2_label)

    messages.append({"role": "user", "content": agent.structure_user_msg})
    messages[0] = {"role": "system", "content": agent.structure_prompt}

    try:
        reply = _safe_stream(cfg, messages, quiet=True)
    except Exception as exc:
        console.print(f"[red]LLM error:[/red] {exc}")
        return None

    messages.append({"role": "assistant", "content": reply})

    parsed = agent.parse_reply(reply)
    if parsed is None:
        console.print(agent.parse_fail_msg)
        return None

    results = agent.build_results(parsed)
    console.print()
    agent.show_results(results)
    console.print()

    # ── Step 3: Refine ───────────────────────────────────────────────────
    step_header(3, "Review & refine")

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

        messages[0] = {"role": "system", "content": agent.refine_prompt}
        messages.append({"role": "user", "content": answer})
        try:
            reply = _safe_stream(cfg, messages, quiet=True)
        except Exception as exc:
            console.print(f"[red]LLM error:[/red] {exc}")
            return None
        messages.append({"role": "assistant", "content": reply})

        revised = agent.parse_reply(reply)
        if revised is not None:
            parsed = revised
            results = agent.build_results(parsed)
            console.print()
            agent.show_results(results)
            console.print()
        else:
            console.print(f"[dim]Assistant:[/dim] {reply}")
            console.print()

    # ── Persist ──────────────────────────────────────────────────────────
    agent.persist_results(results, cfg)
    return results


# ── Helpers ──────────────────────────────────────────────────────────────


def _intro_panel(agent: AgentConfig, description: str):
    """Build the introductory Rich Panel."""
    from rich.panel import Panel

    return Panel(
        f"[bold]{description}[/bold]\n\n"
        f"[dim]The agent will analyze and may ask you questions before "
        f"{agent.intro_suffix}.[/dim]",
        title=f"{agent.intro_emoji}  {agent.intro_title}",
        border_style="cyan",
    )
