"""CLI entrypoint for Clawrity."""

import click

from clawrity import __version__


@click.group()
@click.version_option(version=__version__, prog_name="clawrity")
def main() -> None:
    """Clawrity — turn vague intentions into clear, actionable tasks."""


@main.command()
@click.argument("description", required=False)
def clarify(description: str | None) -> None:
    """Start a conversational task clarification session."""
    from clawrity.clarify import run_clarify

    run_clarify(description)


@main.command()
@click.argument("description", required=False)
def decompose(description: str | None) -> None:
    """Break down a task into subtasks."""
    from clawrity.decompose import run_decompose

    run_decompose(description)


@main.command()
def prioritize() -> None:
    """Interactively prioritize your task list."""
    click.echo("📊 Prioritization — coming soon.")


@main.command(name="list")
def list_tasks() -> None:
    """List stored tasks."""
    click.echo("📋 Task list — coming soon.")


@main.command()
def onboard() -> None:
    """Guided setup wizard for LLM provider, storage, and notifications."""
    from clawrity.onboard import run_onboard

    run_onboard()


@main.command()
def doctor() -> None:
    """Check configuration health and diagnose issues."""
    from clawrity.doctor import run_doctor

    ok = run_doctor()
    raise SystemExit(0 if ok else 1)
