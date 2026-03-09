"""
tests/test_config.py

Tests for the configuration system (src/genie/config.py).

Covers:
- load_config: returns None when file missing, returns dict when present, handles bad JSON
- save_config: writes JSON to correct path, sets file permissions to 0o600
- create_llm: returns a BaseChatModel (mocked so no API call is made)
- first_run_setup: wizard flow with mocked user input
"""

import json
import stat
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------


class TestLoadConfig:
    """Tests for load_config()."""

    def test_returns_none_when_file_missing(self, tmp_path):
        """If ~/.genie/config.json doesn't exist, load_config returns None."""
        fake_home = tmp_path / "home"
        fake_home.mkdir()

        with patch("pathlib.Path.home", return_value=fake_home):
            from genie.config import load_config

            result = load_config()

        assert result is None

    def test_returns_dict_when_file_present(self, tmp_path):
        """load_config parses and returns the config dict when the file exists."""
        genie_dir = tmp_path / ".genie"
        genie_dir.mkdir()
        config_data = {
            "provider": "anthropic",
            "model": "claude-sonnet-4-20250514",
            "api_keys": {"anthropic": "sk-ant-test"},
        }
        (genie_dir / "config.json").write_text(json.dumps(config_data))

        with patch("pathlib.Path.home", return_value=tmp_path):
            from genie.config import load_config

            result = load_config()

        assert result == config_data

    def test_returns_none_on_malformed_json(self, tmp_path):
        """load_config returns None (and doesn't crash) if the JSON is invalid."""
        genie_dir = tmp_path / ".genie"
        genie_dir.mkdir()
        (genie_dir / "config.json").write_text("not valid json {{{")

        with patch("pathlib.Path.home", return_value=tmp_path):
            from genie.config import load_config

            result = load_config()

        assert result is None


# ---------------------------------------------------------------------------
# save_config
# ---------------------------------------------------------------------------


class TestSaveConfig:
    """Tests for save_config()."""

    def test_writes_config_to_correct_path(self, tmp_path):
        """save_config writes JSON to ~/.genie/config.json."""
        config_data = {
            "provider": "openai",
            "model": "gpt-4o",
            "api_keys": {"openai": "sk-test"},
        }

        with patch("pathlib.Path.home", return_value=tmp_path):
            from genie.config import save_config

            save_config(config_data)

        config_file = tmp_path / ".genie" / "config.json"
        assert config_file.exists()
        loaded = json.loads(config_file.read_text())
        assert loaded == config_data

    def test_creates_genie_dir_if_missing(self, tmp_path):
        """save_config creates ~/.genie/ if it doesn't exist yet."""
        config_data = {"provider": "ollama", "model": "qwen3-coder", "api_keys": {}}

        with patch("pathlib.Path.home", return_value=tmp_path):
            from genie.config import save_config

            save_config(config_data)

        assert (tmp_path / ".genie").is_dir()

    def test_file_permissions_are_user_only(self, tmp_path):
        """save_config sets file permissions to 0o600 (owner read/write only)."""
        config_data = {"provider": "groq", "model": "llama-3.3-70b-versatile", "api_keys": {"groq": "gsk_test"}}

        with patch("pathlib.Path.home", return_value=tmp_path):
            from genie.config import save_config

            save_config(config_data)

        config_file = tmp_path / ".genie" / "config.json"
        file_mode = stat.S_IMODE(config_file.stat().st_mode)
        assert file_mode == 0o600

    def test_round_trip_load_after_save(self, tmp_path):
        """Config saved with save_config can be loaded back by load_config."""
        config_data = {
            "provider": "anthropic",
            "model": "claude-opus-4-6",
            "api_keys": {"anthropic": "sk-ant-abc", "brave": "BSA-xyz"},
        }

        with patch("pathlib.Path.home", return_value=tmp_path):
            from genie.config import load_config, save_config

            save_config(config_data)
            result = load_config()

        assert result == config_data


# ---------------------------------------------------------------------------
# create_llm
# ---------------------------------------------------------------------------


class TestCreateLlm:
    """Tests for create_llm()."""

    def test_returns_chat_model_for_anthropic(self):
        """create_llm returns a BaseChatModel instance for anthropic config."""
        from langchain_core.language_models import BaseChatModel

        config = {
            "provider": "anthropic",
            "model": "claude-sonnet-4-20250514",
            "api_keys": {"anthropic": "sk-ant-fake"},
        }

        mock_model = MagicMock(spec=BaseChatModel)

        with patch("genie.config.init_chat_model", return_value=mock_model) as mock_init:
            from genie.config import create_llm

            result = create_llm(config)

        # Should have called init_chat_model with provider:model string
        mock_init.assert_called_once_with("anthropic:claude-sonnet-4-20250514", api_key="sk-ant-fake")
        assert result is mock_model

    def test_returns_chat_model_for_openai(self):
        """create_llm passes the correct provider:model string for openai."""
        from langchain_core.language_models import BaseChatModel

        config = {"provider": "openai", "model": "gpt-4o", "api_keys": {"openai": "sk-test"}}
        mock_model = MagicMock(spec=BaseChatModel)

        with patch("genie.config.init_chat_model", return_value=mock_model) as mock_init:
            from genie.config import create_llm

            result = create_llm(config)

        mock_init.assert_called_once_with("openai:gpt-4o", api_key="sk-test")
        assert result is mock_model

    def test_ollama_does_not_pass_api_key(self):
        """create_llm does not pass api_key for ollama (local model, no key needed)."""
        config = {"provider": "ollama", "model": "qwen3-coder", "api_keys": {}}
        mock_model = MagicMock()

        with patch("genie.config.init_chat_model", return_value=mock_model) as mock_init:
            from genie.config import create_llm

            create_llm(config)

        # No api_key kwarg should be passed when there's no key in config
        call_kwargs = mock_init.call_args.kwargs
        assert "api_key" not in call_kwargs


# ---------------------------------------------------------------------------
# first_run_setup
# ---------------------------------------------------------------------------


class TestFirstRunSetup:
    """Tests for first_run_setup() interactive wizard."""

    def test_wizard_creates_anthropic_config_without_tavily(self, tmp_path):
        """Wizard with anthropic provider and no Tavily key produces correct config."""
        # Simulate user inputs: provider=1 (anthropic), key, accept default model, no tavily
        user_inputs = [
            "1",             # select provider: anthropic
            "sk-ant-test",   # API key
            "",              # accept default model
        ]

        with (
            patch("pathlib.Path.home", return_value=tmp_path),
            patch("genie.config.Prompt.ask", side_effect=user_inputs),
            patch("genie.config.Confirm.ask", return_value=False),  # no Tavily
        ):
            from genie.config import first_run_setup

            config = first_run_setup()

        assert config["provider"] == "anthropic"
        assert config["api_keys"]["anthropic"] == "sk-ant-test"
        assert "tavily" not in config["api_keys"]

    def test_wizard_saves_config_to_disk(self, tmp_path):
        """Wizard writes config.json after completion."""
        with (
            patch("pathlib.Path.home", return_value=tmp_path),
            patch("genie.config.Prompt.ask", side_effect=["1", "sk-ant-key", ""]),
            patch("genie.config.Confirm.ask", return_value=False),
        ):
            from genie.config import first_run_setup

            first_run_setup()

        assert (tmp_path / ".genie" / "config.json").exists()

    def test_wizard_saves_tavily_key_when_user_opts_in(self, tmp_path):
        """Wizard saves Tavily API key when user chooses to enable web search."""
        with (
            patch("pathlib.Path.home", return_value=tmp_path),
            # Prompt.ask: provider, api_key, model default, tavily key
            patch("genie.config.Prompt.ask", side_effect=["1", "sk-ant-key", "", "tvly-test-key"]),
            patch("genie.config.Confirm.ask", return_value=True),  # yes to Tavily
        ):
            from genie.config import first_run_setup

            config = first_run_setup()

        assert config["api_keys"].get("tavily") == "tvly-test-key"
