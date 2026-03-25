"""Thin wrapper around LiteLLM for Clawrity LLM calls."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from litellm import completion

from clawrity.config import LOCAL_PROVIDERS, ClawrityConfig

Message = dict[str, str]  # {"role": "...", "content": "..."}


def _base_kwargs(cfg: ClawrityConfig) -> dict[str, Any]:
    """Build the common kwargs dict shared by all LiteLLM calls."""
    kwargs: dict[str, Any] = {"model": cfg.llm.litellm_model()}

    if cfg.llm.api_key:
        kwargs["api_key"] = cfg.llm.api_key

    base_url = cfg.llm.effective_base_url()
    if base_url:
        kwargs["api_base"] = base_url

    if cfg.llm.provider in LOCAL_PROVIDERS and not cfg.llm.api_key:
        kwargs["api_key"] = "not-needed"

    return kwargs


def ping(cfg: ClawrityConfig) -> str:
    """Send a tiny test message and return the model's reply."""
    kwargs = _base_kwargs(cfg)
    kwargs["messages"] = [{"role": "user", "content": "Reply with: ok"}]
    kwargs["max_tokens"] = 8

    resp = completion(**kwargs)
    return resp.choices[0].message.content.strip()


def chat(cfg: ClawrityConfig, messages: list[Message]) -> str:
    """Send a conversation and return the assistant's reply text."""
    kwargs = _base_kwargs(cfg)
    kwargs["messages"] = messages

    resp = completion(**kwargs)
    return resp.choices[0].message.content.strip()


def chat_stream(cfg: ClawrityConfig, messages: list[Message]) -> Generator[str, None, None]:
    """Stream a conversation, yielding text chunks as they arrive."""
    kwargs = _base_kwargs(cfg)
    kwargs["messages"] = messages
    kwargs["stream"] = True

    resp = completion(**kwargs)
    for chunk in resp:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta
