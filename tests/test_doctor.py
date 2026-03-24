"""Tests for the doctor command."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from clawrity.config import ClawrityConfig, LLMConfig, Provider, StorageConfig, save_config
from clawrity.doctor import run_doctor


@pytest.fixture()
def configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Set up a temporary config dir with a valid config."""
    monkeypatch.setattr("clawrity.config.CLAWRITY_DIR", tmp_path)
    monkeypatch.setattr("clawrity.config.CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr("clawrity.doctor.CONFIG_PATH", tmp_path / "config.toml")

    cfg = ClawrityConfig(
        llm=LLMConfig(provider=Provider.LM_STUDIO, model="lm_studio/qwen"),
        storage=StorageConfig(path=str(tmp_path / "data.db")),
    )
    save_config(cfg)
    return cfg


def test_doctor_no_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("clawrity.doctor.CONFIG_PATH", tmp_path / "nope.toml")
    assert run_doctor() is False


def test_doctor_valid_config_ping_ok(configured):
    with patch("clawrity.llm.ping", return_value="ok"):
        assert run_doctor() is True


def test_doctor_valid_config_ping_fail(configured):
    with patch("clawrity.llm.ping", side_effect=ConnectionError("refused")):
        assert run_doctor() is False
