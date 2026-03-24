"""Tests for configuration model and TOML persistence."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from clawrity.config import (
    DEFAULT_BASE_URLS,
    DEFAULT_MODELS,
    KEYED_PROVIDERS,
    LOCAL_PROVIDERS,
    ClawrityConfig,
    LLMConfig,
    Provider,
    StorageConfig,
    _to_toml,
    load_config,
    save_config,
)


# ── Provider enum ──────────────────────────────────────────────────────────


def test_provider_values():
    assert Provider.LM_STUDIO.value == "lm_studio"
    assert Provider("openai") == Provider.OPENAI


def test_keyed_vs_local_are_disjoint():
    assert KEYED_PROVIDERS.isdisjoint(LOCAL_PROVIDERS)


# ── LLMConfig ──────────────────────────────────────────────────────────────


def test_effective_model_uses_default():
    llm = LLMConfig(provider=Provider.ANTHROPIC)
    assert llm.effective_model() == DEFAULT_MODELS[Provider.ANTHROPIC]


def test_effective_model_explicit():
    llm = LLMConfig(provider=Provider.OLLAMA, model="ollama/mistral")
    assert llm.effective_model() == "ollama/mistral"


def test_effective_base_url_local():
    llm = LLMConfig(provider=Provider.LM_STUDIO)
    assert llm.effective_base_url() == DEFAULT_BASE_URLS[Provider.LM_STUDIO]


def test_effective_base_url_explicit_overrides():
    llm = LLMConfig(provider=Provider.OLLAMA, base_url="http://myhost:9999")
    assert llm.effective_base_url() == "http://myhost:9999"


def test_effective_base_url_cloud_is_none():
    llm = LLMConfig(provider=Provider.OPENAI)
    assert llm.effective_base_url() is None


# ── Defaults ───────────────────────────────────────────────────────────────


def test_clawrityconfig_defaults():
    cfg = ClawrityConfig()
    assert cfg.llm.provider == Provider.OPENAI
    assert cfg.storage.path.endswith("data.db")


# ── TOML round-trip ────────────────────────────────────────────────────────


def test_to_toml_basic():
    cfg = ClawrityConfig(
        llm=LLMConfig(provider=Provider.LM_STUDIO, model="lm_studio/qwen"),
        storage=StorageConfig(path="/tmp/test.db"),
    )
    toml_str = _to_toml(cfg)
    assert 'provider = "lm_studio"' in toml_str
    assert 'model = "lm_studio/qwen"' in toml_str
    assert 'path = "/tmp/test.db"' in toml_str


def test_to_toml_includes_api_key_when_set():
    cfg = ClawrityConfig(llm=LLMConfig(api_key="sk-test"))
    toml_str = _to_toml(cfg)
    assert 'api_key = "sk-test"' in toml_str


def test_to_toml_excludes_api_key_when_none():
    cfg = ClawrityConfig()
    toml_str = _to_toml(cfg)
    assert "api_key" not in toml_str


def test_save_and_load_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("clawrity.config.CLAWRITY_DIR", tmp_path)
    monkeypatch.setattr("clawrity.config.CONFIG_PATH", tmp_path / "config.toml")

    original = ClawrityConfig(
        llm=LLMConfig(
            provider=Provider.OLLAMA,
            model="ollama/phi3",
            base_url="http://localhost:11434",
        ),
        storage=StorageConfig(path=str(tmp_path / "tasks.db")),
    )
    save_config(original)

    loaded = load_config()
    assert loaded.llm.provider == original.llm.provider
    assert loaded.llm.model == original.llm.model
    assert loaded.llm.base_url == original.llm.base_url
    assert loaded.storage.path == original.storage.path


def test_load_config_missing_file_returns_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("clawrity.config.CONFIG_PATH", tmp_path / "nope.toml")
    cfg = load_config()
    assert cfg == ClawrityConfig()
