"""Thin wrapper around LiteLLM for Clawrity LLM calls."""

from __future__ import annotations

from litellm import completion

from clawrity.config import LOCAL_PROVIDERS, ClawrityConfig


def ping(cfg: ClawrityConfig) -> str:
    """Send a tiny test message and return the model's reply.

    Raises on connection / auth errors so callers can report clearly.
    """
    kwargs: dict = {
        "model": cfg.llm.litellm_model(),
        "messages": [{"role": "user", "content": "Reply with: ok"}],
        "max_tokens": 8,
    }

    if cfg.llm.api_key:
        kwargs["api_key"] = cfg.llm.api_key

    base_url = cfg.llm.effective_base_url()
    if base_url:
        kwargs["api_base"] = base_url

    if cfg.llm.provider in LOCAL_PROVIDERS and not cfg.llm.api_key:
        kwargs["api_key"] = "not-needed"

    resp = completion(**kwargs)
    return resp.choices[0].message.content.strip()
