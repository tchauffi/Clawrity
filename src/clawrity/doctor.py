"""``clawrity doctor`` — diagnose configuration and connectivity."""

from __future__ import annotations

import os
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from clawrity.config import (
    CONFIG_PATH,
    ENV_KEY_NAMES,
    KEYED_PROVIDERS,
    ClawrityConfig,
    load_config,
)

console = Console()


def _check(label: str, ok: bool, detail: str = "") -> tuple[str, bool, str]:
    return (label, ok, detail)


def run_doctor() -> bool:
    """Run all health checks, print results, return True if all pass."""
    checks: list[tuple[str, bool, str]] = []

    # 1. Config file exists
    checks.append(
        _check(
            "Config file",
            CONFIG_PATH.exists(),
            str(CONFIG_PATH) if CONFIG_PATH.exists() else "missing — run `clawrity onboard`",
        )
    )

    if not CONFIG_PATH.exists():
        _print_results(checks)
        return False

    # 2. Config parses
    try:
        cfg = load_config()
        checks.append(_check("Config valid", True, "parsed OK"))
    except Exception as exc:
        checks.append(_check("Config valid", False, str(exc)))
        _print_results(checks)
        return False

    # 3. Provider set
    checks.append(_check("Provider", True, cfg.llm.provider.value))

    # 4. Model set
    model = cfg.llm.effective_model()
    checks.append(_check("Model", bool(model), model or "not configured"))

    # 5. API key (if needed)
    if cfg.llm.provider in KEYED_PROVIDERS:
        env_name = ENV_KEY_NAMES.get(cfg.llm.provider, "")
        has_key = bool(cfg.llm.api_key) or bool(os.environ.get(env_name))
        detail = (
            "set in config"
            if cfg.llm.api_key
            else (f"found in ${env_name}" if has_key else f"missing — set in config or ${env_name}")
        )
        checks.append(_check("API key", has_key, detail))
    else:
        checks.append(_check("API key", True, "not required (local provider)"))

    # 6. Base URL (for local providers)
    base_url = cfg.llm.effective_base_url()
    if base_url:
        checks.append(_check("Base URL", True, base_url))

    # 7. Storage path writable
    db_path = Path(cfg.storage.path).expanduser()
    parent_ok = db_path.parent.exists() or _can_create(db_path.parent)
    checks.append(
        _check(
            "Storage path",
            parent_ok,
            str(db_path) if parent_ok else f"cannot create {db_path.parent}",
        )
    )

    # 8. LLM connectivity (optional, might be slow)
    checks.append(_ping_check(cfg))

    _print_results(checks)
    return all(ok for _, ok, _ in checks)


def _can_create(p: Path) -> bool:
    try:
        p.mkdir(parents=True, exist_ok=True)
        return True
    except OSError:
        return False


def _ping_check(cfg: ClawrityConfig) -> tuple[str, bool, str]:
    try:
        from clawrity.llm import ping

        reply = ping(cfg)
        return _check("LLM ping", True, f"replied: {reply!r}")
    except Exception as exc:
        msg = str(exc)
        # Truncate long error messages
        if len(msg) > 120:
            msg = msg[:117] + "..."
        return _check("LLM ping", False, msg)


def _print_results(checks: list[tuple[str, bool, str]]) -> None:
    table = Table(show_lines=False)
    table.add_column("", width=3)
    table.add_column("Check", style="bold")
    table.add_column("Detail")

    all_ok = True
    for label, ok, detail in checks:
        icon = "[green]✓[/green]" if ok else "[red]✗[/red]"
        if not ok:
            all_ok = False
        table.add_row(icon, label, detail)

    title = "[green]All checks passed[/green]" if all_ok else "[red]Some checks failed[/red]"
    console.print(Panel(table, title=f"🩺  Clawrity Doctor — {title}", border_style="cyan"))
