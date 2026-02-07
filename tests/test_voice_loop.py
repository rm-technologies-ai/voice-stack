"""Tests for the voice conversation loop (TDD — all hardware mocked)."""

import pytest
from unittest.mock import MagicMock, patch

from src.shared.config import VoiceStackConfig
from src.shared.protocols import TranscriptionResult, TranscriptionSegment
from src.conversation.voice_loop import VoiceLoop


class TestVoiceLoopInit:
    def test_init_with_injected_deps(self):
        stt = MagicMock()
        tts = MagicMock()
        llm = MagicMock()
        cfg = VoiceStackConfig()

        loop = VoiceLoop(config=cfg, stt=stt, tts=tts, llm=llm)
        assert loop.stt is stt
        assert loop.tts is tts
        assert loop.llm is llm

    def test_init_stores_config(self):
        cfg = VoiceStackConfig()
        loop = VoiceLoop(config=cfg, stt=MagicMock(), tts=MagicMock(), llm=MagicMock())
        assert loop.config is cfg


class TestVoiceLoopSingleTurn:
    def test_process_turn_calls_pipeline(self):
        """Test single turn: STT → LLM → TTS."""
        stt = MagicMock()
        tts = MagicMock()
        llm = MagicMock()

        stt.transcribe_realtime.return_value = "What time is it?"
        llm.generate.return_value = "It's about 3pm."

        cfg = VoiceStackConfig()
        loop = VoiceLoop(config=cfg, stt=stt, tts=tts, llm=llm)

        user_text, response_text = loop.process_turn()

        stt.transcribe_realtime.assert_called_once()
        llm.generate.assert_called_once()
        tts.speak.assert_called_once_with("It's about 3pm.")
        assert user_text == "What time is it?"
        assert response_text == "It's about 3pm."

    def test_empty_transcription_skips_llm(self):
        stt = MagicMock()
        tts = MagicMock()
        llm = MagicMock()
        stt.transcribe_realtime.return_value = ""

        cfg = VoiceStackConfig()
        loop = VoiceLoop(config=cfg, stt=stt, tts=tts, llm=llm)

        result = loop.process_turn()
        assert result is None
        llm.generate.assert_not_called()
        tts.speak.assert_not_called()

    def test_whitespace_only_skips_llm(self):
        stt = MagicMock()
        tts = MagicMock()
        llm = MagicMock()
        stt.transcribe_realtime.return_value = "   \n  "

        cfg = VoiceStackConfig()
        loop = VoiceLoop(config=cfg, stt=stt, tts=tts, llm=llm)

        result = loop.process_turn()
        assert result is None
        llm.generate.assert_not_called()

    def test_llm_receives_system_prompt(self):
        stt = MagicMock()
        tts = MagicMock()
        llm = MagicMock()
        stt.transcribe_realtime.return_value = "hello"
        llm.generate.return_value = "hi"

        cfg = VoiceStackConfig()
        cfg.llm.system_prompt = "You are CORTEX."
        loop = VoiceLoop(config=cfg, stt=stt, tts=tts, llm=llm)
        loop.process_turn()

        call_kwargs = llm.generate.call_args
        # system prompt should be passed
        assert "CORTEX" in str(call_kwargs)
