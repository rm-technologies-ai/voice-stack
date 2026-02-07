"""Tests for the configuration system (TDD — written before implementation is final)."""

import tempfile
from pathlib import Path

import yaml
import pytest

from src.shared.config import (
    VoiceStackConfig,
    STTConfig,
    TTSConfig,
    LLMConfig,
    MeetingsConfig,
    ExportConfig,
    load_config,
    _deep_merge,
    _dict_to_dataclass,
)


class TestDeepMerge:
    def test_flat_merge(self):
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        assert _deep_merge(base, override) == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self):
        base = {"stt": {"model": "tiny", "device": "cpu"}}
        override = {"stt": {"model": "medium.en"}}
        result = _deep_merge(base, override)
        assert result["stt"]["model"] == "medium.en"
        assert result["stt"]["device"] == "cpu"

    def test_empty_override(self):
        base = {"a": 1}
        assert _deep_merge(base, {}) == {"a": 1}

    def test_empty_base(self):
        override = {"a": 1}
        assert _deep_merge({}, override) == {"a": 1}


class TestDictToDataclass:
    def test_stt_config(self):
        data = {"engine": "faster-whisper", "model": "large-v3", "beam_size": 3}
        cfg = _dict_to_dataclass(STTConfig, data)
        assert cfg.engine == "faster-whisper"
        assert cfg.model == "large-v3"
        assert cfg.beam_size == 3
        # Defaults preserved
        assert cfg.language == "en"

    def test_nested_dataclass(self):
        data = {
            "stt": {"model": "tiny.en"},
            "llm": {"model": "qwen2.5:3b"},
        }
        cfg = _dict_to_dataclass(VoiceStackConfig, data)
        assert cfg.stt.model == "tiny.en"
        assert cfg.llm.model == "qwen2.5:3b"
        # Defaults preserved
        assert cfg.tts.engine == "chatterbox"

    def test_ignores_unknown_keys(self):
        data = {"engine": "faster-whisper", "unknown_field": True}
        cfg = _dict_to_dataclass(STTConfig, data)
        assert cfg.engine == "faster-whisper"
        assert not hasattr(cfg, "unknown_field")


class TestVoiceStackConfigDefaults:
    def test_default_config_has_correct_types(self):
        cfg = VoiceStackConfig()
        assert isinstance(cfg.stt, STTConfig)
        assert isinstance(cfg.tts, TTSConfig)
        assert isinstance(cfg.llm, LLMConfig)
        assert isinstance(cfg.meetings, MeetingsConfig)

    def test_default_stt_values(self):
        cfg = VoiceStackConfig()
        assert cfg.stt.engine == "faster-whisper"
        assert cfg.stt.model == "medium.en"
        assert cfg.stt.device == "cuda"

    def test_default_llm_values(self):
        cfg = VoiceStackConfig()
        assert cfg.llm.provider == "ollama"
        assert cfg.llm.base_url == "http://localhost:11434"

    def test_default_vram_budget(self):
        cfg = VoiceStackConfig()
        assert cfg.vram.budget_mb == 7500


class TestLoadConfig:
    def test_load_from_explicit_path(self, tmp_path):
        config_data = {
            "stt": {"model": "tiny.en"},
            "llm": {"model": "test-model"},
        }
        config_file = tmp_path / "test-config.yaml"
        config_file.write_text(yaml.dump(config_data))

        cfg = load_config(str(config_file))
        assert cfg.stt.model == "tiny.en"
        assert cfg.llm.model == "test-model"

    def test_load_nonexistent_path_uses_defaults(self):
        cfg = load_config("/nonexistent/path.yaml")
        assert isinstance(cfg, VoiceStackConfig)
        assert cfg.stt.model == "medium.en"

    def test_load_preserves_unspecified_defaults(self, tmp_path):
        config_data = {"stt": {"model": "large-v3"}}
        config_file = tmp_path / "partial.yaml"
        config_file.write_text(yaml.dump(config_data))

        cfg = load_config(str(config_file))
        assert cfg.stt.model == "large-v3"
        assert cfg.stt.device == "cuda"  # default preserved
        assert cfg.tts.engine == "chatterbox"  # unrelated default preserved

    def test_export_config_defaults(self):
        cfg = VoiceStackConfig()
        assert cfg.meetings.export.include_timestamps is True
        assert cfg.meetings.export.include_speakers is True
        assert cfg.meetings.export.format == "markdown"
