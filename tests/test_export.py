"""Tests for meeting export (TDD)."""

import pytest
from pathlib import Path

from src.shared.config import VoiceStackConfig
from src.shared.protocols import Exporter
from src.meetings.export import MeetingExporter, _slugify, _fmt_duration


class TestSlugify:
    def test_basic(self):
        assert _slugify("Hello World") == "hello-world"

    def test_special_characters(self):
        assert _slugify("Q1 Review (Final)") == "q1-review-final"

    def test_truncates_long_strings(self):
        long = "a" * 100
        assert len(_slugify(long)) <= 60

    def test_empty_string(self):
        assert _slugify("") == ""

    def test_underscores_converted(self):
        assert _slugify("my_file_name") == "my-file-name"


class TestFmtDuration:
    def test_minutes_and_seconds(self):
        assert _fmt_duration(125) == "2m 5s"

    def test_hours(self):
        assert _fmt_duration(3661) == "1h 1m"

    def test_zero(self):
        assert _fmt_duration(0) == "0m 0s"

    def test_under_minute(self):
        assert _fmt_duration(45) == "0m 45s"


class TestMeetingExporter:
    def test_init_from_config(self):
        cfg = VoiceStackConfig()
        exporter = MeetingExporter(cfg)
        assert exporter.include_timestamps is True
        assert exporter.include_speakers is True

    def test_satisfies_exporter_protocol(self):
        cfg = VoiceStackConfig()
        exporter = MeetingExporter(cfg)
        assert isinstance(exporter, Exporter)

    def test_export_creates_file(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.export.output_dir = str(tmp_path)
        exporter = MeetingExporter(cfg)

        path = exporter.export(
            transcript="Hello, this is a test.",
            summary="Test summary.",
            source_file="test_audio.wav",
        )
        result_path = Path(path)
        assert result_path.exists()
        content = result_path.read_text()
        assert "Hello, this is a test." in content
        assert "Test summary." in content

    def test_export_with_title(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.export.output_dir = str(tmp_path)
        exporter = MeetingExporter(cfg)

        path = exporter.export(
            transcript="content",
            summary="summary",
            source_file="audio.wav",
            title="Sprint Planning",
        )
        content = Path(path).read_text()
        assert "Sprint Planning" in content

    def test_export_no_summary(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.export.output_dir = str(tmp_path)
        exporter = MeetingExporter(cfg)

        path = exporter.export(transcript="content", source_file="a.wav")
        content = Path(path).read_text()
        assert "No summary generated" in content

    def test_export_obsidian_frontmatter(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.export.output_dir = str(tmp_path)
        exporter = MeetingExporter(cfg)

        path = exporter.export(
            transcript="content",
            summary="summary",
            source_file="audio.wav",
            obsidian=True,
            speakers=["Alice", "Bob"],
        )
        content = Path(path).read_text()
        assert "---" in content
        assert "type: meeting-notes" in content
        assert "Alice" in content

    def test_export_includes_speakers(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.export.output_dir = str(tmp_path)
        exporter = MeetingExporter(cfg)

        path = exporter.export(
            transcript="content",
            source_file="a.wav",
            speakers=["Alice", "Bob"],
        )
        content = Path(path).read_text()
        assert "Alice" in content
        assert "Bob" in content

    def test_export_creates_output_dir(self, tmp_path):
        output_dir = tmp_path / "nested" / "dir"
        cfg = VoiceStackConfig()
        cfg.meetings.export.output_dir = str(output_dir)
        exporter = MeetingExporter(cfg)

        path = exporter.export(transcript="test", source_file="a.wav")
        assert Path(path).exists()
        assert output_dir.exists()
