"""Tests for meeting batch processing (TDD — all hardware mocked)."""

import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

from src.shared.config import VoiceStackConfig
from src.shared.protocols import TranscriptionResult, TranscriptionSegment
from src.meetings.batch_process import BatchProcessor, format_transcript, _fmt_time


class TestFmtTime:
    def test_zero(self):
        assert _fmt_time(0) == "00:00:00"

    def test_minutes(self):
        assert _fmt_time(125) == "00:02:05"

    def test_hours(self):
        assert _fmt_time(3661) == "01:01:01"


class TestFormatTranscript:
    def test_basic_format(self):
        segments = [
            {"text": "Hello", "start": 0, "end": 1, "speaker": "Alice"},
            {"text": "Hi there", "start": 1, "end": 2, "speaker": "Bob"},
        ]
        result = format_transcript(segments, include_speakers=True, include_timestamps=True)
        assert "Hello" in result
        assert "Hi there" in result
        assert "Alice" in result
        assert "Bob" in result

    def test_no_speakers(self):
        segments = [
            {"text": "Hello", "start": 0, "end": 1, "speaker": "Alice"},
        ]
        result = format_transcript(segments, include_speakers=False, include_timestamps=True)
        assert "Hello" in result
        assert "Alice" not in result

    def test_no_timestamps(self):
        segments = [
            {"text": "Hello", "start": 0, "end": 1, "speaker": "Alice"},
        ]
        result = format_transcript(segments, include_speakers=True, include_timestamps=False)
        assert "Hello" in result
        assert "00:00:00" not in result

    def test_empty_segments(self):
        result = format_transcript([], include_speakers=True, include_timestamps=True)
        assert result == ""

    def test_skips_empty_text(self):
        segments = [
            {"text": "", "start": 0, "end": 1, "speaker": "Alice"},
            {"text": "Real content", "start": 1, "end": 2, "speaker": "Bob"},
        ]
        result = format_transcript(segments, include_speakers=True, include_timestamps=False)
        assert "Real content" in result

    def test_same_speaker_not_repeated(self):
        segments = [
            {"text": "First line", "start": 0, "end": 1, "speaker": "Alice"},
            {"text": "Second line", "start": 1, "end": 2, "speaker": "Alice"},
        ]
        result = format_transcript(segments, include_speakers=True, include_timestamps=False)
        assert result.count("Alice") == 1


class TestBatchProcessor:
    def test_init_from_config(self):
        cfg = VoiceStackConfig()
        llm = MagicMock()
        exporter = MagicMock()
        proc = BatchProcessor(cfg, llm=llm, exporter=exporter)
        assert proc.config is cfg

    def test_format_transcript_integration(self):
        """Test that BatchProcessor.format_transcript delegates correctly."""
        cfg = VoiceStackConfig()
        llm = MagicMock()
        exporter = MagicMock()
        proc = BatchProcessor(cfg, llm=llm, exporter=exporter)

        segments = [
            {"text": "Test", "start": 0, "end": 1, "speaker": "Speaker1"},
        ]
        result = proc.format_transcript(segments)
        assert "Test" in result

    def test_summarize_delegates_to_llm(self):
        cfg = VoiceStackConfig()
        llm = MagicMock()
        llm.generate.return_value = "Meeting summary"
        exporter = MagicMock()

        proc = BatchProcessor(cfg, llm=llm, exporter=exporter)
        result = proc.summarize("transcript text")
        assert result == "Meeting summary"
        llm.generate.assert_called_once()

    def test_export_delegates_to_exporter(self):
        cfg = VoiceStackConfig()
        llm = MagicMock()
        exporter = MagicMock()
        exporter.export.return_value = "/path/to/output.md"

        proc = BatchProcessor(cfg, llm=llm, exporter=exporter)
        path = proc.export("audio.wav", "transcript", "summary")
        assert path == "/path/to/output.md"
        exporter.export.assert_called_once()
