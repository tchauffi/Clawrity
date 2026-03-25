"""Thin wrapper around LiteLLM for Clawrity LLM calls."""

from __future__ import annotations

import logging
from collections.abc import Generator
from typing import Any, NamedTuple

from litellm import completion
from litellm import get_model_info as _litellm_get_model_info
from litellm import token_counter as _litellm_token_counter

from clawrity.config import LOCAL_PROVIDERS, ClawrityConfig

logger = logging.getLogger(__name__)

Message = dict[str, str]  # {"role": "...", "content": "..."}

# ── Defaults ─────────────────────────────────────────────────────────────

_FALLBACK_CONTEXT_WINDOW = 4096
"""Conservative fallback when the model's context window cannot be determined."""

_REPLY_RESERVE_RATIO = 0.20
"""Fraction of the context window reserved for the model's reply."""

_MIN_REPLY_RESERVE = 512
"""Absolute minimum tokens reserved for the reply, even on tiny windows."""

_TAIL_KEEP = 4
"""Number of most-recent messages always preserved during compression."""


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


# ── Token counting ───────────────────────────────────────────────────────


def count_tokens(cfg: ClawrityConfig, messages: list[Message]) -> int:
    """Count the approximate number of tokens in *messages*.

    Uses LiteLLM's ``token_counter`` which picks a tokeniser based on the
    model name (exact for OpenAI/Anthropic, ``cl100k_base`` fallback for
    unknown models).  Never raises.
    """
    try:
        return _litellm_token_counter(
            model=cfg.llm.litellm_model(),
            messages=messages,
        )
    except Exception:
        # Absolute last resort — rough estimate.
        return sum(len(m.get("content", "")) // 4 for m in messages)


def get_context_window(cfg: ClawrityConfig) -> int:
    """Return the effective context window size in tokens.

    Resolution order:
    1. ``cfg.llm.max_context_tokens`` (user override in config.toml).
    2. ``litellm.get_model_info(model)["max_input_tokens"]``.
    3. ``_FALLBACK_CONTEXT_WINDOW`` (4 096).
    """
    # 1. Explicit override.
    if cfg.llm.max_context_tokens is not None:
        return cfg.llm.max_context_tokens

    # 2. Auto-detect via LiteLLM.
    model = cfg.llm.litellm_model()
    try:
        info = _litellm_get_model_info(model)
        max_input = info.get("max_input_tokens") or info.get("max_tokens")
        if max_input and isinstance(max_input, int) and max_input > 0:
            return max_input
    except Exception:
        logger.debug("Could not auto-detect context window for %s", model)

    # 3. Fallback.
    return _FALLBACK_CONTEXT_WINDOW


def _reply_budget(context_window: int) -> int:
    """Tokens reserved for the model's reply."""
    return max(int(context_window * _REPLY_RESERVE_RATIO), _MIN_REPLY_RESERVE)


def _input_budget(context_window: int) -> int:
    """Max tokens the prompt (messages) may occupy."""
    return context_window - _reply_budget(context_window)


# ── Context compression ─────────────────────────────────────────────────


def _summarise_message(msg: Message) -> str:
    """Produce a short text summary of a single conversation turn."""
    role = msg.get("role", "unknown")
    content = msg.get("content", "")
    # Trim to first ~200 chars to keep the summary compact.
    preview = content[:200].replace("\n", " ")
    if len(content) > 200:
        preview += "..."
    return f"[{role}] {preview}"


def compress_messages(
    cfg: ClawrityConfig,
    messages: list[Message],
) -> list[Message]:
    """Return a (possibly shortened) copy of *messages* that fits the budget.

    **Strategy:**

    - Always keep ``messages[0]`` (system prompt) and ``messages[1]``
      (original user description) — these anchor the task context.
    - Always keep the last ``_TAIL_KEEP`` messages — the model needs
      recent context to produce a coherent reply.
    - If total tokens exceed the input budget, progressively compress the
      *middle* turns (between the head and tail) by replacing them with a
      single summary message.
    - If it still doesn't fit after summarising the middle, progressively
      trim the summary itself.
    """
    context_window = get_context_window(cfg)
    budget = _input_budget(context_window)
    current_tokens = count_tokens(cfg, messages)

    if current_tokens <= budget:
        return messages  # Nothing to do.

    logger.debug(
        "Context compression triggered: %d tokens > %d budget (window=%d)",
        current_tokens,
        budget,
        context_window,
    )

    # Split into: head (system + first user) | middle | tail (recent turns).
    head_count = min(2, len(messages))
    tail_count = min(_TAIL_KEEP, len(messages) - head_count)

    head = messages[:head_count]
    tail = messages[len(messages) - tail_count :] if tail_count > 0 else []
    middle = (
        messages[head_count : len(messages) - tail_count]
        if tail_count > 0
        else messages[head_count:]
    )

    if not middle:
        # Nothing to compress — the conversation is very short but the
        # system prompt + user message are already large.
        return messages

    # Build a condensed summary of the middle turns.
    summary_lines = [_summarise_message(m) for m in middle]
    summary_text = (
        "[ The following is a condensed summary of the earlier conversation. ]\n"
        + "\n".join(summary_lines)
    )
    summary_msg: Message = {"role": "user", "content": summary_text}

    compressed = [*head, summary_msg, *tail]
    compressed_tokens = count_tokens(cfg, compressed)

    if compressed_tokens <= budget:
        logger.debug(
            "Compressed %d middle messages into summary (%d -> %d tokens)",
            len(middle),
            current_tokens,
            compressed_tokens,
        )
        return compressed

    # Still over budget — progressively trim the summary text.
    while compressed_tokens > budget and len(summary_lines) > 1:
        summary_lines.pop(0)  # Drop oldest summary line.
        summary_text = "[ Condensed summary of earlier conversation (trimmed). ]\n" + "\n".join(
            summary_lines
        )
        summary_msg = {"role": "user", "content": summary_text}
        compressed = [*head, summary_msg, *tail]
        compressed_tokens = count_tokens(cfg, compressed)

    if compressed_tokens <= budget:
        logger.debug(
            "Trimmed summary to fit (%d tokens)",
            compressed_tokens,
        )
        return compressed

    # Last resort: drop the summary entirely, keep head + tail.
    compressed = [*head, *tail]
    compressed_tokens = count_tokens(cfg, compressed)
    logger.debug(
        "Dropped all middle context, head+tail = %d tokens (budget=%d)",
        compressed_tokens,
        budget,
    )
    return compressed


# ── LLM call wrappers ───────────────────────────────────────────────────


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
