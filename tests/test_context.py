"""Tests for context window management (token counting + compression)."""

from __future__ import annotations

from unittest.mock import patch

from clawrity.config import ClawrityConfig, LLMConfig, Provider, StorageConfig
from clawrity.llm import (
    Message,
    _FALLBACK_CONTEXT_WINDOW,
    _MIN_REPLY_RESERVE,
    _REPLY_RESERVE_RATIO,
    _TAIL_KEEP,
    _input_budget,
    _reply_budget,
    _summarise_message,
    compress_messages,
    count_tokens,
    get_context_window,
)


# ── Fixtures ─────────────────────────────────────────────────────────────


def _cfg(
    *,
    max_context_tokens: int | None = None,
    provider: Provider = Provider.OPENAI,
    model: str = "gpt-4o",
) -> ClawrityConfig:
    """Build a test config."""
    return ClawrityConfig(
        llm=LLMConfig(
            provider=provider,
            model=model,
            max_context_tokens=max_context_tokens,
        ),
        storage=StorageConfig(path="/tmp/test.db"),
    )


def _make_messages(count: int, content_size: int = 100) -> list[Message]:
    """Build a conversation with *count* messages.

    Always starts with a system + user pair, then alternates assistant/user.
    """
    msgs: list[Message] = [
        {"role": "system", "content": "You are a helpful assistant. " * 10},
        {"role": "user", "content": "Please help me with: " + "x" * content_size},
    ]
    for i in range(count - 2):
        role = "assistant" if i % 2 == 0 else "user"
        msgs.append({"role": role, "content": f"Turn {i}: " + "y" * content_size})
    return msgs


# ── count_tokens ─────────────────────────────────────────────────────────


class TestCountTokens:
    def test_returns_positive_int(self):
        cfg = _cfg()
        msgs = [{"role": "user", "content": "Hello world"}]
        result = count_tokens(cfg, msgs)
        assert isinstance(result, int)
        assert result > 0

    def test_more_content_means_more_tokens(self):
        cfg = _cfg()
        short = [{"role": "user", "content": "Hi"}]
        long = [{"role": "user", "content": "Hello " * 500}]
        assert count_tokens(cfg, long) > count_tokens(cfg, short)

    def test_empty_messages(self):
        cfg = _cfg()
        result = count_tokens(cfg, [])
        assert isinstance(result, int)
        assert result >= 0

    def test_fallback_on_error(self):
        """If litellm.token_counter raises, we get a char/4 estimate."""
        cfg = _cfg()
        msgs = [{"role": "user", "content": "a" * 400}]
        with patch("clawrity.llm._litellm_token_counter", side_effect=RuntimeError):
            result = count_tokens(cfg, msgs)
        assert result == 100  # 400 chars / 4


# ── get_context_window ───────────────────────────────────────────────────


class TestGetContextWindow:
    def test_explicit_override(self):
        cfg = _cfg(max_context_tokens=8192)
        assert get_context_window(cfg) == 8192

    def test_auto_detect_from_litellm(self):
        cfg = _cfg()
        info = {"max_input_tokens": 128000, "max_tokens": 128000}
        with patch("clawrity.llm._litellm_get_model_info", return_value=info):
            assert get_context_window(cfg) == 128000

    def test_fallback_when_litellm_raises(self):
        cfg = _cfg(provider=Provider.LM_STUDIO, model="custom-model")
        with patch("clawrity.llm._litellm_get_model_info", side_effect=Exception):
            assert get_context_window(cfg) == _FALLBACK_CONTEXT_WINDOW

    def test_fallback_when_litellm_returns_none(self):
        cfg = _cfg()
        info = {"max_input_tokens": None, "max_tokens": None}
        with patch("clawrity.llm._litellm_get_model_info", return_value=info):
            assert get_context_window(cfg) == _FALLBACK_CONTEXT_WINDOW

    def test_override_takes_precedence_over_auto(self):
        cfg = _cfg(max_context_tokens=2048)
        info = {"max_input_tokens": 128000, "max_tokens": 128000}
        with patch("clawrity.llm._litellm_get_model_info", return_value=info):
            assert get_context_window(cfg) == 2048


# ── Budget helpers ───────────────────────────────────────────────────────


class TestBudgetHelpers:
    def test_reply_budget_ratio(self):
        assert _reply_budget(10000) == int(10000 * _REPLY_RESERVE_RATIO)

    def test_reply_budget_minimum(self):
        assert _reply_budget(100) == _MIN_REPLY_RESERVE

    def test_input_budget_complement(self):
        window = 8192
        assert _input_budget(window) == window - _reply_budget(window)


# ── _summarise_message ───────────────────────────────────────────────────


class TestSummariseMessage:
    def test_short_message(self):
        result = _summarise_message({"role": "user", "content": "Hello"})
        assert result == "[user] Hello"

    def test_long_message_truncated(self):
        content = "a" * 500
        result = _summarise_message({"role": "assistant", "content": content})
        assert len(result) < 250
        assert result.endswith("...")
        assert result.startswith("[assistant]")

    def test_newlines_flattened(self):
        result = _summarise_message({"role": "user", "content": "line1\nline2\nline3"})
        assert "\n" not in result


# ── compress_messages ────────────────────────────────────────────────────


class TestCompressMessages:
    def _mock_count(self, messages: list[Message]) -> int:
        """Simple mock: each message = 50 tokens."""
        return len(messages) * 50

    def test_no_compression_when_under_budget(self):
        """Messages that fit should be returned as-is (same object)."""
        cfg = _cfg(max_context_tokens=10000)
        msgs = _make_messages(4, content_size=50)
        with patch("clawrity.llm.count_tokens", side_effect=lambda c, m: len(m) * 50):
            result = compress_messages(cfg, msgs)
        assert result is msgs  # Same object — no copy.

    def test_compression_preserves_head_and_tail(self):
        """System + first user + last N messages must survive compression."""
        cfg = _cfg(max_context_tokens=4096)

        # 12 messages, each ~300 tokens = 3600 tokens > budget of ~3277.
        msgs = _make_messages(12, content_size=50)

        def fake_count(_cfg, m):
            return len(m) * 300

        with patch("clawrity.llm.count_tokens", side_effect=fake_count):
            result = compress_messages(cfg, msgs)

        # Head preserved.
        assert result[0]["role"] == "system"
        assert result[1]["role"] == "user"

        # Tail preserved (last _TAIL_KEEP messages).
        original_tail = msgs[-_TAIL_KEEP:]
        result_tail = result[-_TAIL_KEEP:]
        for orig, comp in zip(original_tail, result_tail, strict=True):
            assert orig["content"] == comp["content"]

        # A summary message exists in the middle.
        summary = result[2]
        assert "condensed summary" in summary["content"].lower()

    def test_compression_reduces_message_count(self):
        cfg = _cfg(max_context_tokens=4096)
        msgs = _make_messages(12, content_size=50)

        def fake_count(_cfg, m):
            return len(m) * 300

        with patch("clawrity.llm.count_tokens", side_effect=fake_count):
            result = compress_messages(cfg, msgs)

        assert len(result) < len(msgs)

    def test_tiny_conversation_not_compressed(self):
        """A 2-message conversation (system + user) should never compress."""
        cfg = _cfg(max_context_tokens=4096)
        msgs = _make_messages(2, content_size=50)

        def fake_count(_cfg, m):
            return len(m) * 50

        with patch("clawrity.llm.count_tokens", side_effect=fake_count):
            result = compress_messages(cfg, msgs)

        # Nothing to compress (no middle messages), returned as-is.
        assert len(result) == 2

    def test_heavy_compression_drops_summary(self):
        """When even the summary is too large, fall back to head + tail."""
        cfg = _cfg(max_context_tokens=4096)
        msgs = _make_messages(20, content_size=200)

        def fake_count(_cfg, m):
            # Always over budget unless only head+tail remain.
            total = sum(len(msg.get("content", "")) // 4 for msg in m)
            return max(total, len(m) * 500)

        with patch("clawrity.llm.count_tokens", side_effect=fake_count):
            result = compress_messages(cfg, msgs)

        # Should have dropped all middle context.
        assert len(result) <= 2 + _TAIL_KEEP


# ── Config serialisation roundtrip ────────────────────────────────────────


class TestConfigMaxContextTokens:
    def test_toml_includes_max_context_tokens(self):
        from clawrity.config import _to_toml

        cfg = _cfg(max_context_tokens=16384)
        toml = _to_toml(cfg)
        assert "max_context_tokens = 16384" in toml

    def test_toml_omits_max_context_tokens_when_none(self):
        from clawrity.config import _to_toml

        cfg = _cfg()
        toml = _to_toml(cfg)
        assert "max_context_tokens" not in toml
