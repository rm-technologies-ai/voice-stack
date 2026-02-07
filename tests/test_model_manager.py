"""Tests for model manager (TDD)."""

import pytest
from pathlib import Path

from src.shared.model_manager import MODEL_VRAM, get_model_path, ensure_dir


class TestModelVRAM:
    def test_known_models_have_vram(self):
        assert "faster-whisper-medium.en" in MODEL_VRAM
        assert "chatterbox-turbo" in MODEL_VRAM
        assert "pyannote-diarization" in MODEL_VRAM

    def test_vram_values_are_non_negative(self):
        for name, vram in MODEL_VRAM.items():
            assert vram >= 0, f"{name} has negative VRAM: {vram}"

    def test_gpu_models_have_positive_vram(self):
        gpu_models = {k: v for k, v in MODEL_VRAM.items() if v > 0}
        assert len(gpu_models) >= 3  # At least whisper, chatterbox, pyannote


class TestGetModelPath:
    def test_returns_path_under_cache(self):
        path = get_model_path("test-model")
        assert "voice-stack" in str(path)
        assert "models" in str(path)
        assert "test-model" in str(path)


class TestEnsureDir:
    def test_creates_directory(self, tmp_path):
        target = tmp_path / "a" / "b" / "c"
        result = ensure_dir(target)
        assert result.exists()
        assert result.is_dir()

    def test_existing_dir_no_error(self, tmp_path):
        result = ensure_dir(tmp_path)
        assert result.exists()
