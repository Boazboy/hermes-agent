"""Tests for GatewayRunner._format_session_info — session config surfacing."""

import pytest
from unittest.mock import patch

from gateway.run import GatewayRunner


@pytest.fixture()
def runner():
    """Create a bare GatewayRunner without __init__."""
    return GatewayRunner.__new__(GatewayRunner)


def _patch_info(tmp_path, config_yaml, model, runtime):
    """Return a context-manager stack that patches _format_session_info deps."""
    cfg_path = tmp_path / "config.yaml"
    if config_yaml is not None:
        cfg_path.write_text(config_yaml)
    return (
        patch("gateway.run._hermes_home", tmp_path),
        patch("gateway.run._resolve_gateway_model", return_value=model),
        patch("gateway.run._resolve_runtime_agent_kwargs", return_value=runtime),
    )


class TestFormatSessionInfo:

    def test_includes_model_name(self, runner, tmp_path):
        p1, p2, p3 = _patch_info(tmp_path, "model:\n  default: anthropic/claude-opus-4.6\n  provider: openrouter\n",
                                  "anthropic/claude-opus-4.6",
                                  {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "api_key": "k"})
        with p1, p2, p3:
            info = runner._format_session_info()
        assert "claude-opus-4.6" in info

    def test_includes_provider(self, runner, tmp_path):
        p1, p2, p3 = _patch_info(tmp_path, "model:\n  default: test-model\n  provider: openrouter\n",
                                  "test-model",
                                  {"provider": "openrouter", "base_url": "", "api_key": ""})
        with p1, p2, p3:
            info = runner._format_session_info()
        assert "Openrouter" in info

    def test_config_context_length(self, runner, tmp_path):
        p1, p2, p3 = _patch_info(tmp_path, "model:\n  default: test-model\n  context_length: 32768\n",
                                  "test-model",
                                  {"provider": "custom", "base_url": "", "api_key": ""})
        with p1, p2, p3:
            info = runner._format_session_info()
        assert "32768" in info
        assert "config" in info

    def test_default_fallback_hint(self, runner, tmp_path):
        p1, p2, p3 = _patch_info(tmp_path, "model:\n  default: unknown-model-xyz\n",
                                  "unknown-model-xyz",
                                  {"provider": "", "base_url": "", "api_key": ""})
        with p1, p2, p3:
            info = runner._format_session_info()
        assert "256000" in info
        assert "model.context_length" in info

    def test_local_endpoint_shown(self, runner, tmp_path):
        p1, p2, p3 = _patch_info(
            tmp_path,
            "model:\n  default: qwen3:8b\n  provider: custom\n  base_url: http://localhost:11434/v1\n  context_length: 8192\n",
            "qwen3:8b",
            {"provider": "custom", "base_url": "http://localhost:11434/v1", "api_key": ""})
        with p1, p2, p3:
            info = runner._format_session_info()
        assert "Ollama" in info
        assert "localhost:11434" in info
        assert "8192" in info

    def test_profile_status_header_includes_runtime_sections(self, runner, tmp_path):
        p1, p2, p3 = _patch_info(
            tmp_path,
            "model:\n  default: gpt-oss:20b\n  provider: custom\n  base_url: http://127.0.0.1:11434/v1\n  context_length: 131072\nagent:\n  reasoning_effort: low\n",
            "gpt-oss:20b",
            {"provider": "custom", "base_url": "http://127.0.0.1:11434/v1", "api_key": ""})
        with p1, p2, p3:
            info = runner._format_session_info(include_header=True, profile_name="default", gateway_name="telegram")
        assert "**Hermes Runtime Status**" in info
        assert "**Hermes Profile:**" in info
        assert "Default" in info
        assert "**Provider:**" in info
        assert "Ollama" in info
        assert "**Active Model:**" in info
        assert "GPT-OSS 20B" in info
        assert "`gpt-oss:20b`" in info
        assert "**Reasoning:**" in info
        assert "Low" in info
        assert "**Context:**" in info
        assert "131072" in info
        assert "**Endpoint:**" in info
        assert "http://127.0.0.1:11434/v1" in info
        assert "**Gateway:**" in info
        assert "Telegram" in info

    def test_profile_status_honors_session_model_override(self, runner, tmp_path):
        session_key = "agent:main:telegram:dm:c1"
        runner._session_model_overrides = {
            session_key: {
                "model": "ariel:latest",
                "provider": "custom",
                "base_url": "http://127.0.0.1:11434/v1",
                "api_key": "ollama",
                "api_mode": "chat_completions",
            }
        }
        runner._session_reasoning_overrides = {
            session_key: {"effort": "minimal"}
        }

        p1, p2, p3 = _patch_info(
            tmp_path,
            "model:\n  default: gpt-oss:20b\n  provider: custom\n  base_url: http://127.0.0.1:11434/v1\n  context_length: 131072\nagent:\n  reasoning_effort: low\n",
            "gpt-oss:20b",
            {"provider": "custom", "base_url": "http://127.0.0.1:11434/v1", "api_key": "ollama"})
        with p1, p2, p3:
            info = runner._format_session_info(session_key=session_key)

        assert "ariel:latest" in info
        assert "GPT-OSS 20B" not in info
        assert "Minimal" in info

    def test_cloud_endpoint_shown(self, runner, tmp_path):
        p1, p2, p3 = _patch_info(tmp_path, "model:\n  default: test-model\n  provider: openrouter\n",
                                  "test-model",
                                  {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "api_key": "k"})
        with p1, p2, p3:
            info = runner._format_session_info()
        assert "Endpoint" in info
        assert "https://openrouter.ai/api/v1" in info

    def test_million_context_format(self, runner, tmp_path):
        p1, p2, p3 = _patch_info(tmp_path, "model:\n  default: test-model\n  context_length: 1000000\n",
                                  "test-model",
                                  {"provider": "", "base_url": "", "api_key": ""})
        with p1, p2, p3:
            info = runner._format_session_info()
        assert "1000000" in info

    def test_missing_config(self, runner, tmp_path):
        """No config.yaml should not crash."""
        p1, p2, p3 = _patch_info(tmp_path, None,  # don't create config
                                  "anthropic/claude-sonnet-4.6",
                                  {"provider": "openrouter", "base_url": "", "api_key": ""})
        with p1, p2, p3:
            info = runner._format_session_info()
        assert "Model" in info
        assert "Context" in info

    def test_runtime_resolution_failure_doesnt_crash(self, runner, tmp_path):
        """If runtime resolution raises, should still produce output."""
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("model:\n  default: test-model\n  context_length: 4096\n")
        with patch("gateway.run._hermes_home", tmp_path), \
             patch("gateway.run._resolve_gateway_model", return_value="test-model"), \
             patch("gateway.run._resolve_runtime_agent_kwargs", side_effect=RuntimeError("no creds")):
            info = runner._format_session_info()
        assert "4096" in info
        assert "config" in info
