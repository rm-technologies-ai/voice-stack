"""Tests for wake word detector (TDD — no mic required, uses mocks)."""

import threading
import time
import pytest
from unittest.mock import MagicMock, patch

from src.shared.config import VoiceStackConfig
from src.shared.protocols import WakeWordEngine
from src.conversation.wake_word import WakeWordDetector


class TestWakeWordDetectorInit:
    def test_init_from_config(self):
        cfg = VoiceStackConfig()
        detector = WakeWordDetector(cfg)
        assert detector.model_name == "hey_jarvis"
        assert detector.threshold == 0.5

    def test_custom_threshold(self):
        cfg = VoiceStackConfig()
        cfg.wake_word.threshold = 0.7
        cfg.wake_word.model = "alexa"
        detector = WakeWordDetector(cfg)
        assert detector.threshold == 0.7
        assert detector.model_name == "alexa"

    def test_satisfies_protocol(self):
        cfg = VoiceStackConfig()
        detector = WakeWordDetector(cfg)
        assert isinstance(detector, WakeWordEngine)

    def test_initial_state_not_running(self):
        cfg = VoiceStackConfig()
        detector = WakeWordDetector(cfg)
        assert detector._running is False

    def test_context_manager(self):
        cfg = VoiceStackConfig()
        detector = WakeWordDetector(cfg)
        with detector:
            assert detector is not None


class TestWakeWordDetectorStop:
    def test_stop_when_not_running(self):
        cfg = VoiceStackConfig()
        detector = WakeWordDetector(cfg)
        detector.stop()  # Should not raise
        assert detector._running is False

    def test_stop_sets_running_false(self):
        cfg = VoiceStackConfig()
        detector = WakeWordDetector(cfg)
        detector._running = True
        detector._thread = MagicMock()
        detector._thread.join = MagicMock()
        detector.stop()
        assert detector._running is False

    def test_double_start_is_noop(self):
        cfg = VoiceStackConfig()
        detector = WakeWordDetector(cfg)
        detector._running = True
        detector.start(on_wake=lambda: None)  # Should be a no-op
        # No error raised
