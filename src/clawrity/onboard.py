"""Interactive onboard wizard — guided first-run setup for Clawrity."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from clawrity.config import (
    CONFIG_PATH,
    DEFAULT_BASE_URLS,
    DEFAULT_MODELS,
    ENV_KEY_NAMES,
    KEYED_PROVIDERS,
    LOCAL_PROVIDERS,
    ClawrityConfig,
    LLMConfig,
    Provider,
    StorageConfig,
    save_config,
)

console = Console()


# ── Provider selection ──────────────────────────────────────────────────────

_PROVIDER_DESCRIPTIONS: dict[Provider, str] = {
    Provider.OPENAI: "OpenAI  (GPT-4o, o3, …)",
    Provider.ANTHROPIC: "Anthropic  (Claude Sonnet, Opus, …)",
    Provider.GOOGLE: "Google  (Gemini 2.5 Flash / Pro)",
    Provider.MISTRAL: "Mistral  (Large, Medium, …)",
    Provider.OLLAMA: "Ollama  (local, open-weight models)",
    Provider.LM_STUDIO: "LM Studio  (local, OpenAI-compatible)",
    Provider.OPENROUTER: "OpenRouter  (multi-provider gateway)",
    Provider.CUSTOM: "Custom  (any OpenAI-compatible endpoint)",
}


def _pick_provider() -> Provider:
    table = Table(title="Supported LLM Providers", show_lines=False)
    table.add_column("#", style="bold cyan", width=4)
    table.add_column("Provider", style="bold")
    table.add_column("Description")

    providers = list(Provider)
    for i, p in enumerate(providers, 1):
        table.add_row(str(i), p.value, _PROVIDER_DESCRIPTIONS.get(p, ""))

    console.print(table)
    choice = Prompt.ask(
        "\nChoose a provider",
        choices=[str(i) for i in range(1, len(providers) + 1)],
        default="6",  # LM Studio
    )
    return providers[int(choice) - 1]


# ── Model selection ─────────────────────────────────────────────────────────


def _pick_model(provider: Provider) -> str:
    default = DEFAULT_MODELS.get(provider, "")
    hint = f" [dim](default: {default})[/dim]" if default else ""
    model = Prompt.ask(f"Model name{hint}", default=default)
    return model


# ── API key / base URL ──────────────────────────────────────────────────────


def _ask_api_key(provider: Provider) -> str | None:
    env_name = ENV_KEY_NAMES.get(provider, "")
    hint = f" (or set [bold]{env_name}[/bold] env var)" if env_name else ""
    key = Prompt.ask(f"API key{hint}", password=True, default="")
    return key or None


def _ask_base_url(provider: Provider) -> str | None:
    default = DEFAULT_BASE_URLS.get(provider, "")
    if provider in LOCAL_PROVIDERS:
        url = Prompt.ask("Base URL", default=default)
        return url or None
    if provider == Provider.CUSTOM:
        url = Prompt.ask("Base URL (required for custom provider)")
        return url
    return None


# ── Storage ─────────────────────────────────────────────────────────────────


def _ask_storage() -> StorageConfig:
    default = str(StorageConfig().path)
    path = Prompt.ask("Database path", default=default)
    return StorageConfig(path=path)


# ── Orchestrator ────────────────────────────────────────────────────────────


def run_onboard() -> ClawrityConfig:
    """Run the full interactive onboard wizard and return the config."""
    console.print(
        Panel(
            "[bold]Welcome to Clawrity![/bold]\n\n"
            "This wizard will set up your LLM provider and storage.\n"
            "You can re-run it anytime with [bold cyan]clawrity onboard[/bold cyan].",
            title="🚀  Clawrity Onboard",
            border_style="cyan",
        )
    )
    console.print()

    # ── LLM ─────────────────────────────────────────────────────────────
    provider = _pick_provider()
    model = _pick_model(provider)

    api_key: str | None = None
    if provider in KEYED_PROVIDERS:
        api_key = _ask_api_key(provider)

    base_url = _ask_base_url(provider)

    llm = LLMConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
    )

    # ── Storage ─────────────────────────────────────────────────────────
    console.print()
    storage = _ask_storage()

    # ── Summary ─────────────────────────────────────────────────────────
    console.print()
    summary = Table(title="Configuration Summary", show_lines=True)
    summary.add_column("Key", style="bold")
    summary.add_column("Value")
    summary.add_row("Provider", provider.value)
    summary.add_row("Model", llm.effective_model())
    summary.add_row("API key", "••••" if api_key else "[dim]not set (use env var)[/dim]")
    url = llm.effective_base_url()
    summary.add_row("Base URL", url or "[dim]default[/dim]")
    summary.add_row("Database", storage.path)
    console.print(summary)

    console.print()
    if not Confirm.ask("Save this configuration?", default=True):
        console.print("[yellow]Aborted — nothing was written.[/yellow]")
        raise SystemExit(0)

    cfg = ClawrityConfig(llm=llm, storage=storage)
    save_config(cfg)
    console.print(f"\n[green]✓[/green] Config written to [bold]{CONFIG_PATH}[/bold]")
    console.print("[dim]Run [bold]clawrity doctor[/bold] to verify your setup.[/dim]\n")
    return cfg
