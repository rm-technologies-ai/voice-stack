"""
End-to-end pipeline test (integration-level, all hardware mocked).

Tests the full flow: config load -> STT -> LLM -> TTS -> export.
Does NOT require GPU, microphone, or Ollama.
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock

from src.shared.config import VoiceStackConfig, load_config
from src.shared.protocols import TranscriptionResult, TranscriptionSegment
from src.conversation.voice_loop import VoiceLoop
from src.conversation.llm_bridge import OllamaBridge
from src.meetings.batch_process import BatchProcessor, format_transcript
from src.meetings.summarize import MeetingSummarizer
from src.meetings.export import MeetingExporter
from src.shared.vram_monitor import VRAMMonitor


class TestConfigLoadPipeline:
    def test_default_config_loads(self):
        cfg = load_config()
        assert isinstance(cfg, VoiceStackConfig)
        assert cfg.stt.model == "medium.en"

    def test_config_from_file(self, tmp_path):
        import yaml
        config_data = {"stt": {"model": "tiny.en"}, "vram": {"budget_mb": 4000}}
        config_file = tmp_path / "test.yaml"
        config_file.write_text(yaml.dump(config_data))

        cfg = load_config(str(config_file))
        assert cfg.stt.model == "tiny.en"
        assert cfg.vram.budget_mb == 4000


class TestConversationPipeline:
    def test_full_turn_with_mocks(self):
        """Test: STT -> LLM -> TTS pipeline with mocks."""
        stt = MagicMock()
        tts = MagicMock()
        llm = MagicMock()

        stt.transcribe_realtime.return_value = "What's the weather like?"
        llm.generate.return_value = "I can't check weather, but it's always sunny in your code."

        cfg = VoiceStackConfig()
        loop = VoiceLoop(config=cfg, stt=stt, tts=tts, llm=llm)

        user_text, response = loop.process_turn()

        assert user_text == "What's the weather like?"
        assert "sunny" in response or "weather" in response.lower() or len(response) > 0
        tts.speak.assert_called_once()

    def test_multiple_turns(self):
        stt = MagicMock()
        tts = MagicMock()
        llm = MagicMock()

        stt.transcribe_realtime.side_effect = ["Hello", "How are you?", ""]
        llm.generate.side_effect = ["Hi there!", "I'm doing well."]

        cfg = VoiceStackConfig()
        loop = VoiceLoop(config=cfg, stt=stt, tts=tts, llm=llm)

        r1 = loop.process_turn()
        assert r1 is not None
        assert r1[0] == "Hello"

        r2 = loop.process_turn()
        assert r2 is not None
        assert r2[0] == "How are you?"

        r3 = loop.process_turn()
        assert r3 is None


class TestMeetingPipeline:
    def test_format_summarize_export(self, tmp_path):
        """Test: format transcript -> summarize -> export."""
        segments = [
            {"text": "Welcome everyone.", "start": 0, "end": 2, "speaker": "Alice"},
            {"text": "Thanks for joining.", "start": 2, "end": 4, "speaker": "Bob"},
            {"text": "Let's review Q1.", "start": 4, "end": 6, "speaker": "Alice"},
        ]

        # Format
        transcript = format_transcript(segments, include_speakers=True, include_timestamps=True)
        assert "Welcome" in transcript
        assert "Alice" in transcript
        assert "Bob" in transcript

        # Summarize (mocked)
        llm = MagicMock()
        llm.generate.return_value = "Meeting discussed Q1 review."

        cfg = VoiceStackConfig()
        summarizer = MeetingSummarizer(cfg, llm=llm)
        summary = summarizer.summarize(transcript)
        assert "Q1" in summary

        # Export
        cfg.meetings.export.output_dir = str(tmp_path)
        exporter = MeetingExporter(cfg)
        path = exporter.export(
            transcript=transcript,
            summary=summary,
            source_file="meeting.wav",
            speakers=["Alice", "Bob"],
        )
        content = Path(path).read_text()
        assert "Welcome" in content
        assert "Q1" in content
        assert "Alice" in content

    def test_batch_processor_delegates(self):
        """Test that BatchProcessor correctly delegates to LLM and exporter."""
        cfg = VoiceStackConfig()
        llm = MagicMock()
        llm.generate.return_value = "Summary text"
        exporter = MagicMock()
        exporter.export.return_value = "/output/notes.md"

        proc = BatchProcessor(cfg, llm=llm, exporter=exporter)

        summary = proc.summarize("transcript")
        assert summary == "Summary text"

        path = proc.export("audio.wav", "transcript", "summary")
        assert path == "/output/notes.md"


class TestVRAMPipeline:
    def test_monitor_lifecycle(self):
        monitor = VRAMMonitor(budget_mb=7500)
        monitor._torch = None  # No GPU in test

        monitor.snapshot("baseline")
        assert len(monitor.snapshots) == 1
        assert monitor.headroom() == 7500
        assert monitor.can_load("chatterbox-turbo") is True

        report = monitor.report()
        assert "baseline" in report


class TestProtocolIntegration:
    def test_ollama_bridge_satisfies_llm_protocol(self):
        from src.shared.protocols import LLMEngine
        cfg = VoiceStackConfig()
        bridge = OllamaBridge(cfg)
        assert isinstance(bridge, LLMEngine)
        bridge.close()

    def test_exporter_satisfies_protocol(self):
        from src.shared.protocols import Exporter
        cfg = VoiceStackConfig()
        cfg.meetings.export.output_dir = "/tmp/voice-stack-test"
        exporter = MeetingExporter(cfg)
        assert isinstance(exporter, Exporter)

    def test_summarizer_satisfies_protocol(self):
        from src.shared.protocols import Summarizer
        cfg = VoiceStackConfig()
        llm = MagicMock()
        summarizer = MeetingSummarizer(cfg, llm=llm)
        assert isinstance(summarizer, Summarizer)
