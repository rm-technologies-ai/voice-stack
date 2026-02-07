"""Tests for the unified orchestrator (TDD — all services mocked)."""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from pathlib import Path

from src.shared.config import VoiceStackConfig
from src.orchestrator import Orchestrator, ServiceStatus


class TestServiceStatus:
    def test_all_down_by_default(self):
        status = ServiceStatus()
        assert status.ollama is False
        assert status.stt_loaded is False
        assert status.tts_loaded is False
        assert status.wake_word_active is False
        assert status.meeting_watcher is False

    def test_summary_all_down(self):
        status = ServiceStatus()
        summary = status.summary()
        assert "ollama" in summary.lower()

    def test_summary_all_up(self):
        status = ServiceStatus(
            ollama=True,
            stt_loaded=True,
            tts_loaded=True,
            wake_word_active=True,
        )
        summary = status.summary()
        assert "ollama" in summary.lower()


class TestOrchestratorInit:
    def test_init_from_config(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)
        assert orch.config is cfg

    def test_status_starts_empty(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)
        status = orch.status()
        assert isinstance(status, ServiceStatus)


class TestOrchestratorOllama:
    def test_check_ollama_available(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)

        mock_llm = MagicMock()
        mock_llm.is_available.return_value = True
        orch._llm = mock_llm

        assert orch.check_ollama() is True

    def test_check_ollama_unavailable(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)

        mock_llm = MagicMock()
        mock_llm.is_available.return_value = False
        orch._llm = mock_llm

        assert orch.check_ollama() is False

    @patch("src.orchestrator.subprocess")
    def test_start_ollama(self, mock_subprocess):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)
        mock_llm = MagicMock()
        mock_llm.is_available.side_effect = [False, True]
        orch._llm = mock_llm

        orch.start_ollama()
        mock_subprocess.Popen.assert_called_once()


class TestOrchestratorModes:
    def test_start_conversation(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)
        orch._llm = MagicMock()
        orch._llm.is_available.return_value = True

        # Should not raise — actual start requires hardware
        # We just verify mode tracking
        orch._active_mode = "conversation"
        assert orch.active_mode == "conversation"

    def test_start_meeting_watch(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)
        orch._active_mode = "meeting-watch"
        assert orch.active_mode == "meeting-watch"

    def test_mode_switch(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)
        orch._active_mode = "conversation"
        orch._active_mode = "meeting-watch"
        assert orch.active_mode == "meeting-watch"


class TestOrchestratorVRAM:
    def test_auto_vram_check_before_mode(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)

        mock_monitor = MagicMock()
        mock_monitor.can_load.return_value = True
        mock_monitor.headroom.return_value = 7000  # 7000 > 6000 required for conversation
        orch._vram_monitor = mock_monitor

        assert orch.can_start_mode("conversation") is True

    def test_vram_insufficient_blocks_mode(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)

        mock_monitor = MagicMock()
        mock_monitor.can_load.return_value = False
        mock_monitor.headroom.return_value = 500
        orch._vram_monitor = mock_monitor

        assert orch.can_start_mode("conversation") is False


class TestOrchestratorShutdown:
    def test_shutdown_resets_mode(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)
        orch._active_mode = "conversation"
        orch.shutdown()
        assert orch.active_mode is None

    def test_shutdown_closes_llm(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)
        mock_llm = MagicMock()
        orch._llm = mock_llm
        orch.shutdown()
        mock_llm.close.assert_called_once()


class TestOrchestratorEnsureModels:
    def test_ensure_models_checks_cache(self, tmp_path):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)
        # Should not raise
        orch.ensure_models(download=False)

    def test_ensure_env_checks_hf_token(self):
        cfg = VoiceStackConfig()
        orch = Orchestrator(cfg)
        warnings = orch.check_environment()
        # HF_TOKEN likely not set in test env
        assert isinstance(warnings, list)
