"""Tests for Meetily live capture watcher (TDD)."""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.shared.config import VoiceStackConfig
from src.meetings.live_capture import MeetilyWatcher


class TestMeetilyWatcherInit:
    def test_init_from_config(self):
        cfg = VoiceStackConfig()
        cfg.meetings.meetily_export_dir = "/tmp/meetily-test"
        watcher = MeetilyWatcher(cfg)
        assert watcher.export_dir == Path("/tmp/meetily-test")

    def test_processed_marker_dir_created(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.meetily_export_dir = str(tmp_path)
        watcher = MeetilyWatcher(cfg)
        watcher.processed_marker_dir = tmp_path / "markers"
        watcher.processed_marker_dir.mkdir(parents=True, exist_ok=True)
        assert watcher.processed_marker_dir.exists()


class TestMeetilyWatcherProcessing:
    def test_is_processed_false_for_new_file(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.meetily_export_dir = str(tmp_path)
        watcher = MeetilyWatcher(cfg)
        watcher.processed_marker_dir = tmp_path / "markers"
        watcher.processed_marker_dir.mkdir()

        test_file = tmp_path / "meeting.wav"
        test_file.touch()
        assert watcher._is_processed(test_file) is False

    def test_mark_processed_creates_marker(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.meetily_export_dir = str(tmp_path)
        watcher = MeetilyWatcher(cfg)
        watcher.processed_marker_dir = tmp_path / "markers"
        watcher.processed_marker_dir.mkdir()

        test_file = tmp_path / "meeting.wav"
        test_file.touch()
        watcher._mark_processed(test_file)
        assert watcher._is_processed(test_file) is True

    def test_get_unprocessed_finds_audio_files(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.meetily_export_dir = str(tmp_path)
        watcher = MeetilyWatcher(cfg)
        watcher.processed_marker_dir = tmp_path / "markers"
        watcher.processed_marker_dir.mkdir()

        # Create test audio files
        (tmp_path / "meeting1.wav").touch()
        (tmp_path / "meeting2.mp3").touch()
        (tmp_path / "notes.txt").touch()  # Not audio

        unprocessed = watcher.get_unprocessed()
        names = [f.name for f in unprocessed]
        assert "meeting1.wav" in names
        assert "meeting2.mp3" in names
        assert "notes.txt" not in names

    def test_get_unprocessed_excludes_processed(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.meetily_export_dir = str(tmp_path)
        watcher = MeetilyWatcher(cfg)
        watcher.processed_marker_dir = tmp_path / "markers"
        watcher.processed_marker_dir.mkdir()

        meeting1 = tmp_path / "meeting1.wav"
        meeting2 = tmp_path / "meeting2.wav"
        meeting1.touch()
        meeting2.touch()

        watcher._mark_processed(meeting1)
        unprocessed = watcher.get_unprocessed()
        names = [f.name for f in unprocessed]
        assert "meeting1.wav" not in names
        assert "meeting2.wav" in names

    def test_get_unprocessed_nonexistent_dir(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.meetily_export_dir = str(tmp_path / "nonexistent")
        watcher = MeetilyWatcher(cfg)
        watcher.processed_marker_dir = tmp_path / "markers"
        watcher.processed_marker_dir.mkdir()

        assert watcher.get_unprocessed() == []

    def test_get_unprocessed_includes_subdirs(self, tmp_path):
        cfg = VoiceStackConfig()
        cfg.meetings.meetily_export_dir = str(tmp_path)
        watcher = MeetilyWatcher(cfg)
        watcher.processed_marker_dir = tmp_path / "markers"
        watcher.processed_marker_dir.mkdir()

        subdir = tmp_path / "2026-02"
        subdir.mkdir()
        (subdir / "deep_meeting.flac").touch()

        unprocessed = watcher.get_unprocessed()
        names = [f.name for f in unprocessed]
        assert "deep_meeting.flac" in names
