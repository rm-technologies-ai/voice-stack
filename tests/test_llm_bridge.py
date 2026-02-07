"""Tests for LLM bridge (TDD — uses httpx mock, no Ollama required)."""

import json
import pytest
from unittest.mock import MagicMock, patch

from src.shared.config import VoiceStackConfig
from src.shared.protocols import LLMEngine
from src.conversation.llm_bridge import OllamaBridge


class TestOllamaBridgeInit:
    def test_init_from_config(self):
        cfg = VoiceStackConfig()
        bridge = OllamaBridge(cfg)
        assert bridge.base_url == "http://localhost:11434"
        assert bridge.model == "llama3.2:3b"
        assert bridge.timeout == 15

    def test_satisfies_llm_protocol(self):
        cfg = VoiceStackConfig()
        bridge = OllamaBridge(cfg)
        assert isinstance(bridge, LLMEngine)

    def test_context_manager(self):
        cfg = VoiceStackConfig()
        with OllamaBridge(cfg) as bridge:
            assert bridge is not None


class TestOllamaBridgeGenerate:
    def _make_bridge(self):
        cfg = VoiceStackConfig()
        bridge = OllamaBridge(cfg)
        return bridge

    def test_generate_returns_response(self):
        bridge = self._make_bridge()
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": "  Hello there!  "}
        mock_client.post.return_value = mock_resp
        bridge._client = mock_client

        result = bridge.generate("Hi")
        assert result == "Hello there!"

    def test_generate_sends_correct_payload(self):
        bridge = self._make_bridge()
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": "ok"}
        mock_client.post.return_value = mock_resp
        bridge._client = mock_client

        bridge.generate("test prompt", system="test system")
        call_args = mock_client.post.call_args
        payload = call_args[1]["json"] if "json" in call_args[1] else call_args[0][1]
        assert payload["model"] == "llama3.2:3b"
        assert payload["prompt"] == "test prompt"
        assert payload["system"] == "test system"
        assert payload["stream"] is False

    def test_generate_timeout_returns_message(self):
        import httpx

        bridge = self._make_bridge()
        mock_client = MagicMock()
        mock_client.post.side_effect = httpx.TimeoutException("timeout")
        bridge._client = mock_client

        result = bridge.generate("test")
        assert "timeout" in result.lower() or "LLM" in result

    def test_generate_error_returns_message(self):
        bridge = self._make_bridge()
        mock_client = MagicMock()
        mock_client.post.side_effect = ConnectionError("refused")
        bridge._client = mock_client

        result = bridge.generate("test")
        assert "error" in result.lower() or "LLM" in result


class TestOllamaBridgeStream:
    def test_stream_yields_tokens(self):
        bridge = OllamaBridge(VoiceStackConfig())
        mock_client = MagicMock()

        lines = [
            json.dumps({"response": "Hello", "done": False}),
            json.dumps({"response": " world", "done": False}),
            json.dumps({"response": "", "done": True}),
        ]

        mock_response = MagicMock()
        mock_response.iter_lines.return_value = iter(lines)
        mock_response.raise_for_status = MagicMock()
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=False)
        mock_client.stream.return_value = mock_response
        bridge._client = mock_client

        tokens = list(bridge.stream("test"))
        assert "Hello" in tokens
        assert " world" in tokens


class TestOllamaBridgeCleanDictation:
    def test_clean_dictation_uses_cleanup_system_prompt(self):
        bridge = OllamaBridge(VoiceStackConfig())
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": "The quarterly review showed a 15% increase in retention."}
        mock_client.post.return_value = mock_resp
        bridge._client = mock_client

        result = bridge.clean_dictation("um so like the the quarterly uh review")
        assert "quarterly review" in result.lower() or len(result) > 0

        call_args = mock_client.post.call_args
        payload = call_args[1]["json"] if "json" in call_args[1] else call_args[0][1]
        assert "cleanup" in payload["system"].lower() or "filler" in payload["system"].lower()


class TestOllamaBridgeAvailability:
    def test_is_available_true(self):
        bridge = OllamaBridge(VoiceStackConfig())
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"models": [{"name": "llama3.2:3b"}]}
        mock_client.get.return_value = mock_resp
        bridge._client = mock_client

        assert bridge.is_available() is True

    def test_is_available_model_not_found(self):
        bridge = OllamaBridge(VoiceStackConfig())
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"models": [{"name": "other-model"}]}
        mock_client.get.return_value = mock_resp
        bridge._client = mock_client

        assert bridge.is_available() is False

    def test_is_available_connection_error(self):
        bridge = OllamaBridge(VoiceStackConfig())
        mock_client = MagicMock()
        mock_client.get.side_effect = ConnectionError()
        bridge._client = mock_client

        assert bridge.is_available() is False
