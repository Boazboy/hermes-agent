"""Tests for Ollama num_ctx context length detection and injection.

Covers:
  agent/model_metadata.py — query_ollama_num_ctx()
  run_agent.py — _ollama_num_ctx detection + extra_body injection
"""

from unittest.mock import patch, MagicMock


from agent.model_metadata import (
    _ollama_repair_context_for_original,
    ensure_ollama_compatible_model,
    query_ollama_num_ctx,
)


# ═══════════════════════════════════════════════════════════════════════
# Level 1: query_ollama_num_ctx — Ollama API interaction
# ═══════════════════════════════════════════════════════════════════════


def _mock_httpx_client(show_response_data, status_code=200):
    """Create a mock httpx.Client context manager that returns given /api/show data."""
    mock_resp = MagicMock(status_code=status_code)
    mock_resp.json.return_value = show_response_data
    mock_client = MagicMock()
    mock_client.post.return_value = mock_resp
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_client)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    return mock_ctx, mock_client


class TestQueryOllamaNumCtx:
    """Test the Ollama /api/show context length query."""

    def test_returns_context_from_model_info(self):
        """Should extract context_length from GGUF model_info metadata."""
        show_data = {
            "model_info": {"llama.context_length": 131072},
            "parameters": "",
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            # httpx is imported inside the function — patch the module import
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("llama3.1:8b", "http://localhost:11434/v1")

        assert result == 131072

    def test_prefers_explicit_num_ctx_from_modelfile(self):
        """If the Modelfile sets num_ctx explicitly, that should take priority."""
        show_data = {
            "model_info": {"llama.context_length": 131072},
            "parameters": "num_ctx 32768\ntemperature 0.7",
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("custom-model", "http://localhost:11434")

        assert result == 32768

    def test_returns_none_for_non_ollama_server(self):
        """Should return None if the server is not Ollama."""
        with patch("agent.model_metadata.detect_local_server_type", return_value="lm-studio"):
            result = query_ollama_num_ctx("model", "http://localhost:1234")
        assert result is None

    def test_returns_none_on_connection_error(self):
        """Should return None if the server is unreachable."""
        with patch("agent.model_metadata.detect_local_server_type", side_effect=Exception("timeout")):
            result = query_ollama_num_ctx("model", "http://localhost:11434")
        assert result is None

    def test_returns_none_on_404(self):
        """Should return None if the model is not found."""
        mock_ctx, _ = _mock_httpx_client({}, status_code=404)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("nonexistent", "http://localhost:11434")

        assert result is None

    def test_strips_provider_prefix(self):
        """Should strip 'local:' prefix from model name before querying."""
        show_data = {
            "model_info": {"qwen2.context_length": 32768},
            "parameters": "",
        }
        mock_ctx, mock_client = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("local:qwen2.5:7b", "http://localhost:11434/v1")

        # Verify the post was called with stripped name (no "local:" prefix)
        call_args = mock_client.post.call_args
        assert call_args[1]["json"]["name"] == "qwen2.5:7b" or call_args[0][1] is not None
        assert result == 32768

    def test_handles_qwen2_architecture_key(self):
        """Different model architectures use different key prefixes in model_info."""
        show_data = {
            "model_info": {"qwen2.context_length": 65536},
            "parameters": "",
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("qwen2.5:32b", "http://localhost:11434")

        assert result == 65536

    def test_returns_none_when_model_info_empty(self):
        """Should return None if model_info has no context_length key."""
        show_data = {
            "model_info": {"llama.embedding_length": 4096},
            "parameters": "",
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("model", "http://localhost:11434")

        assert result is None


class TestOllamaCompatibilityManager:
    """Test managed tag creation for Ollama models below Hermes policy."""

    def test_repair_context_uses_first_multiplier_inside_window(self):
        assert _ollama_repair_context_for_original(24_000, minimum_context=65_536, maximum_context=131_072) == 72_000
        assert _ollama_repair_context_for_original(40_000, minimum_context=65_536, maximum_context=131_072) == 120_000
        assert _ollama_repair_context_for_original(50_000, minimum_context=65_536, maximum_context=131_072) == 125_000
        assert _ollama_repair_context_for_original(60_000, minimum_context=65_536, maximum_context=131_072) == 120_000

    def test_repair_context_clamps_when_no_multiplier_fits(self):
        assert _ollama_repair_context_for_original(15_000, minimum_context=65_536, maximum_context=131_072) == 65_536
        assert _ollama_repair_context_for_original(70_000, minimum_context=65_536, maximum_context=131_072) == 131_072

    def test_uses_original_when_context_meets_policy(self):
        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"), \
             patch("agent.model_metadata.query_ollama_num_ctx", return_value=65536):
            model, ctx, managed = ensure_ollama_compatible_model(
                "llama3.1:8b", "http://localhost:11434/v1", minimum_context=65536
            )

        assert model == "llama3.1:8b"
        assert ctx == 65536
        assert managed is False

    def test_creates_verified_managed_tag_when_context_is_too_small(self):
        mock_resp = MagicMock(status_code=200)
        mock_client = MagicMock()
        mock_client.post.return_value = mock_resp
        mock_ctx = MagicMock()
        mock_ctx.__enter__ = MagicMock(return_value=mock_client)
        mock_ctx.__exit__ = MagicMock(return_value=False)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"), \
             patch("agent.model_metadata.query_ollama_num_ctx", side_effect=[32768, 98304]):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                model, ctx, managed = ensure_ollama_compatible_model(
                    "local:qwen2.5:7b",
                    "http://localhost:11434/v1",
                    minimum_context=65536,
                    repair_context=131072,
                )

        assert model == "qwen2.5:7b-v2"
        assert ctx == 98304
        assert managed is True
        create_call = mock_client.post.call_args
        assert create_call[0][0] == "http://localhost:11434/api/create"
        assert create_call[1]["json"] == {
            "name": "qwen2.5:7b-v2",
            "modelfile": "FROM qwen2.5:7b\nPARAMETER num_ctx 98304\n",
            "stream": False,
        }

    def test_keeps_original_when_managed_tag_verification_fails(self):
        mock_resp = MagicMock(status_code=200)
        mock_client = MagicMock()
        mock_client.post.return_value = mock_resp
        mock_ctx = MagicMock()
        mock_ctx.__enter__ = MagicMock(return_value=mock_client)
        mock_ctx.__exit__ = MagicMock(return_value=False)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"), \
             patch("agent.model_metadata.query_ollama_num_ctx", side_effect=[32768, 32768]):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                model, ctx, managed = ensure_ollama_compatible_model(
                    "tiny-model", "http://localhost:11434", minimum_context=65536
                )

        assert model == "tiny-model"
        assert ctx == 32768
        assert managed is False
