"""Thin wrapper around LiteLLM for Clawrity LLM calls."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any, NamedTuple

from litellm import completion

from clawrity.config import LOCAL_PROVIDERS, ClawrityConfig

Message = dict[str, str]  # {"role": "...", "content": "..."}


class StreamChunk(NamedTuple):
    """A piece of streamed LLM output."""

    type: str  # "thinking" or "content"
    text: str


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


def chat_stream(cfg: ClawrityConfig, messages: list[Message]) -> Generator[StreamChunk, None, None]:
    """Stream a conversation, yielding *StreamChunk* objects.

    Thinking / reasoning tokens (e.g. Claude extended thinking, DeepSeek R1)
    are emitted as ``StreamChunk(type="thinking", ...)``; regular content as
    ``StreamChunk(type="content", ...)``.
    """
    kwargs = _base_kwargs(cfg)
    kwargs["messages"] = messages
    kwargs["stream"] = True

    resp = completion(**kwargs)
    for chunk in resp:
        delta = chunk.choices[0].delta

        # Thinking / reasoning tokens.
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning:
            yield StreamChunk(type="thinking", text=reasoning)

        # Regular content tokens.
        content = delta.content
        if content:
            yield StreamChunk(type="content", text=content)
