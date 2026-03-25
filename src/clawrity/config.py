"""Clawrity configuration model and persistence.

Config lives at ``~/.clawrity/config.toml``.  The onboard wizard writes it;
every other command reads it.
"""

from __future__ import annotations

import enum
import tomllib
from pathlib import Path

from pydantic import BaseModel, Field

CLAWRITY_DIR = Path.home() / ".clawrity"
CONFIG_PATH = CLAWRITY_DIR / "config.toml"


# ── Provider presets ────────────────────────────────────────────────────────


class Provider(enum.StrEnum):
    """Supported LLM provider families."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    MISTRAL = "mistral"
    OLLAMA = "ollama"
    LM_STUDIO = "lm_studio"
    OPENROUTER = "openrouter"
    CUSTOM = "custom"  # any OpenAI-compatible endpoint


# Default models per provider (sensible starting points).
DEFAULT_MODELS: dict[Provider, str] = {
    Provider.OPENAI: "openai/gpt-4o",
    Provider.ANTHROPIC: "anthropic/claude-sonnet-4-20250514",
    Provider.GOOGLE: "gemini/gemini-2.5-flash",
    Provider.MISTRAL: "mistral/mistral-large-latest",
    Provider.OLLAMA: "ollama/llama3.2",
    Provider.LM_STUDIO: "lm_studio/default",
    Provider.OPENROUTER: "openrouter/auto",
    Provider.CUSTOM: "",
}

# Providers that need an API key.
KEYED_PROVIDERS = {
    Provider.OPENAI,
    Provider.ANTHROPIC,
    Provider.GOOGLE,
    Provider.MISTRAL,
    Provider.OPENROUTER,
}

# Providers that run a local server.
LOCAL_PROVIDERS = {Provider.OLLAMA, Provider.LM_STUDIO, Provider.CUSTOM}

# LiteLLM prefix to use for each provider.
_LITELLM_PREFIX: dict[Provider, str] = {
    Provider.OPENAI: "openai",
    Provider.ANTHROPIC: "anthropic",
    Provider.GOOGLE: "gemini",
    Provider.MISTRAL: "mistral",
    Provider.OLLAMA: "ollama",
    Provider.LM_STUDIO: "openai",  # LM Studio is OpenAI-compatible
    Provider.OPENROUTER: "openrouter",
    Provider.CUSTOM: "openai",  # custom endpoints are OpenAI-compatible
}

# Default base URLs for local providers.
DEFAULT_BASE_URLS: dict[Provider, str] = {
    Provider.OLLAMA: "http://localhost:11434",
    Provider.LM_STUDIO: "http://localhost:1234/v1",
}

# Environment variable names per provider (LiteLLM convention).
ENV_KEY_NAMES: dict[Provider, str] = {
    Provider.OPENAI: "OPENAI_API_KEY",
    Provider.ANTHROPIC: "ANTHROPIC_API_KEY",
    Provider.GOOGLE: "GEMINI_API_KEY",
    Provider.MISTRAL: "MISTRAL_API_KEY",
    Provider.OPENROUTER: "OPENROUTER_API_KEY",
}


# ── Config schema ──────────────────────────────────────────────────────────


class LLMConfig(BaseModel):
    provider: Provider = Provider.OPENAI
    model: str = ""
    api_key: str | None = None
    base_url: str | None = None
    max_context_tokens: int | None = None
    """Optional hard override for the model's context window size.

    When set, this value is used instead of auto-detection via LiteLLM.
    Useful for local models whose context window cannot be probed.
    """

    def effective_model(self) -> str:
        """Return the model string, falling back to the provider default."""
        return self.model or DEFAULT_MODELS.get(self.provider, "")

    def litellm_model(self) -> str:
        """Return a model string that LiteLLM can route correctly.

        Ensures the model is prefixed with the right LiteLLM provider
        (e.g. ``openai/my-model`` for LM Studio).
        """
        model = self.effective_model()
        prefix = _LITELLM_PREFIX.get(self.provider)
        if not prefix or not model:
            return model
        # Already has this prefix → leave it alone.
        if model.startswith(f"{prefix}/"):
            return model
        # Has a *different* known prefix → replace it.
        for p in _LITELLM_PREFIX.values():
            if model.startswith(f"{p}/"):
                return model  # explicit prefix takes priority
        return f"{prefix}/{model}"

    def effective_base_url(self) -> str | None:
        return self.base_url or DEFAULT_BASE_URLS.get(self.provider)


class StorageConfig(BaseModel):
    path: str = str(CLAWRITY_DIR / "data.db")


class ClawrityConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


# ── I/O helpers ─────────────────────────────────────────────────────────────


def load_config() -> ClawrityConfig:
    """Load config from disk, falling back to defaults."""
    if not CONFIG_PATH.exists():
        return ClawrityConfig()
    with CONFIG_PATH.open("rb") as f:
        raw = tomllib.load(f)
    return ClawrityConfig.model_validate(raw)


def save_config(cfg: ClawrityConfig) -> None:
    """Write config to ``~/.clawrity/config.toml``."""
    CLAWRITY_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(_to_toml(cfg), encoding="utf-8")


def _to_toml(cfg: ClawrityConfig) -> str:
    """Minimal TOML serialiser (no extra dependency)."""
    lines: list[str] = []

    lines.append("[llm]")
    lines.append(f'provider = "{cfg.llm.provider.value}"')
    lines.append(f'model = "{cfg.llm.effective_model()}"')
    if cfg.llm.api_key:
        lines.append(f'api_key = "{cfg.llm.api_key}"')
    url = cfg.llm.effective_base_url()
    if url:
        lines.append(f'base_url = "{url}"')
    if cfg.llm.max_context_tokens is not None:
        lines.append(f"max_context_tokens = {cfg.llm.max_context_tokens}")

    lines.append("")
    lines.append("[storage]")
    lines.append(f'path = "{cfg.storage.path}"')
    lines.append("")
    return "\n".join(lines) + "\n"
