"""Shared Rich UI helpers for Clawrity agent commands."""

from __future__ import annotations

import queue
import threading
import time

from rich.console import Console
from rich.rule import Rule

from clawrity.config import ClawrityConfig
from clawrity.llm import Message, chat_stream

console = Console()


# ── Step header ──────────────────────────────────────────────────────────


def step_header(number: int, label: str) -> None:
    """Print a numbered agent step header."""
    console.print()
    console.print(Rule(f"[bold cyan]Step {number}[/bold cyan]  {label}", style="dim"))
    console.print()


# ── Streaming helpers ────────────────────────────────────────────────────


def stream_reply(
    cfg: ClawrityConfig,
    messages: list[Message],
    *,
    quiet: bool = False,
) -> str:
    """Stream the LLM reply with a live thinking indicator.

    When *quiet* is True the content tokens are collected silently behind a
    spinner — useful when we expect structured JSON that will be displayed
    as a rich panel/table instead.  Thinking tokens are still shown.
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
                        if not has_thinking:
                            status.update(f"[dim]\N{BRAIN} Generating... ({elapsed:.1f}s)[/dim]")
                        else:
                            status.start()
                            status.update("[dim]\N{BRAIN} Generating...[/dim]")
                    else:
                        status.stop()
                        if not has_thinking:
                            console.print(f"[dim]\N{BRAIN} Thought for {elapsed:.1f}s[/dim]")
                if not quiet:
                    console.print(item.text, end="", highlight=False)
                chunks.append(item.text)
    finally:
        status.stop()
        thread.join(timeout=5)

    if not quiet:
        console.print()
    return "".join(chunks).strip()
