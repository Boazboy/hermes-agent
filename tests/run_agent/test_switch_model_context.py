"""Tests that switch_model does not inherit stale context_length overrides."""

from unittest.mock import MagicMock, patch

from run_agent import AIAgent
from agent.context_compressor import ContextCompressor


def _make_agent_with_compressor(config_context_length=None) -> AIAgent:
    """Build a minimal AIAgent with a context_compressor, skipping __init__."""
    agent = AIAgent.__new__(AIAgent)

    # Primary model settings
    agent.model = "primary-model"
    agent.provider = "openrouter"
    agent.base_url = "https://openrouter.ai/api/v1"
    agent.api_key = "sk-primary"
    agent.api_mode = "chat_completions"
    agent.client = MagicMock()
    agent.quiet_mode = True

    # Store the initial config_context_length override used at agent construction.
    agent._config_context_length = config_context_length

    # Context compressor with primary model values
    compressor = ContextCompressor(
        model="primary-model",
        threshold_percent=0.50,
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-primary",
        provider="openrouter",
        quiet_mode=True,
        config_context_length=config_context_length,
    )
    agent.context_compressor = compressor

    # For switch_model
    agent._primary_runtime = {}

    return agent


@patch("agent.model_metadata.get_model_context_length", return_value=131_072)
def test_switch_model_clears_previous_config_context_length(mock_ctx_len):
    """Switching models must not reuse the previous model.context_length override."""
    agent = _make_agent_with_compressor(config_context_length=32_768)

    assert agent.context_compressor.model == "primary-model"
    assert agent.context_compressor.context_length == 32_768  # From config override

    # Switch model
    agent.switch_model("new-model", "openrouter", api_key="sk-new", base_url="https://openrouter.ai/api/v1")

    # Verify the old config override is not passed to the new model.
    mock_ctx_len.assert_called_once()
    call_kwargs = mock_ctx_len.call_args.kwargs
    assert call_kwargs.get("config_context_length") is None

    # Verify compressor was updated from the newly resolved model metadata.
    assert agent.context_compressor.model == "new-model"
    assert agent.context_compressor.context_length == 131_072


def test_switch_model_without_config_context_length():
    """When switching models without config override, config_context_length should be None."""
    agent = _make_agent_with_compressor(config_context_length=None)

    with patch("agent.model_metadata.get_model_context_length", return_value=128_000) as mock_ctx_len:
        # Switch model
        agent.switch_model("new-model", "openrouter", api_key="sk-new", base_url="https://openrouter.ai/api/v1")

        # Verify get_model_context_length was called with None
        mock_ctx_len.assert_called_once()
        call_kwargs = mock_ctx_len.call_args.kwargs
        assert call_kwargs.get("config_context_length") is None


def test_switch_model_refreshes_ollama_num_ctx_for_local_endpoint():
    """Local /model switches must not inherit the previous Ollama num_ctx."""
    agent = _make_agent_with_compressor(config_context_length=None)
    setattr(agent, "provider", "custom")
    agent.base_url = "http://127.0.0.1:11434/v1"
    setattr(agent, "_ollama_num_ctx", 131_072)

    with (
        patch("agent.model_metadata.get_model_context_length", return_value=65_536),
        patch("agent.model_metadata.query_ollama_num_ctx", return_value=65_536) as mock_num_ctx,
    ):
        agent.switch_model("mistral-small3.1:latest-v2", "custom", api_key="ollama", base_url="http://127.0.0.1:11434/v1")

    assert mock_num_ctx.call_args_list[-1].args == (
        "mistral-small3.1:latest-v2",
        "http://127.0.0.1:11434/v1",
    )
    assert mock_num_ctx.call_args_list[-1].kwargs == {"api_key": "ollama"}
    assert getattr(agent, "_ollama_num_ctx") == 65_536


def test_switch_model_clears_ollama_num_ctx_for_cloud_endpoint():
    """Switching away from local Ollama clears local-only request options."""
    agent = _make_agent_with_compressor(config_context_length=None)
    setattr(agent, "_ollama_num_ctx", 131_072)

    with patch("agent.model_metadata.get_model_context_length", return_value=200_000):
        agent.switch_model("gpt-5.5", "openai-codex", api_key="sk-new", base_url="https://chatgpt.com/backend-api/codex")

    assert getattr(agent, "_ollama_num_ctx") is None
