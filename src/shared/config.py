"""
Typed configuration loading for voice-stack.

Loads config from ~/.voice-stack/config.yaml with defaults from
config/default.yaml. Uses dataclasses for type safety (SRP).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class STTConfig:
    engine: str = "faster-whisper"
    model: str = "medium.en"
    language: str = "en"
    compute_type: str = "float16"
    device: str = "cuda"
    beam_size: int = 5
    vad_parameters: dict = field(default_factory=lambda: {"min_silence_duration_ms": 500})


@dataclass
class TTSConfig:
    engine: str = "chatterbox"
    emotion_exaggeration: float = 0.5
    reference_audio: Optional[str] = None


@dataclass
class LLMConfig:
    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    model: str = "llama3.2:3b"
    system_prompt: str = (
        "You are CORTEX, a helpful voice assistant. Keep responses concise "
        "and conversational — aim for 1-3 sentences unless asked for more detail."
    )


@dataclass
class ConversationConfig:
    ollama_timeout_s: int = 15


@dataclass
class WakeWordConfig:
    model: str = "hey_jarvis"
    threshold: float = 0.5
    custom_model_path: Optional[str] = None


@dataclass
class WhisperXConfig:
    model: str = "medium.en"
    compute_type: str = "float16"
    batch_size: int = 16
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None


@dataclass
class SummaryConfig:
    model: Optional[str] = None
    template: str = (
        "Summarize this meeting transcript. Include:\n"
        "- Key decisions made\n"
        "- Action items (with owner if identifiable)\n"
        "- Open questions\n"
        "- Next steps\n"
        "Format as Markdown."
    )


@dataclass
class ExportConfig:
    output_dir: str = "~/Documents/meeting-notes"
    format: str = "markdown"
    include_timestamps: bool = True
    include_speakers: bool = True


@dataclass
class MeetingsConfig:
    meetily_export_dir: str = ""
    whisperx: WhisperXConfig = field(default_factory=WhisperXConfig)
    summary: SummaryConfig = field(default_factory=SummaryConfig)
    export: ExportConfig = field(default_factory=ExportConfig)


@dataclass
class VRAMConfig:
    budget_mb: int = 7500


@dataclass
class VoiceStackConfig:
    """Root configuration object for the entire voice-stack."""

    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    wake_word: WakeWordConfig = field(default_factory=WakeWordConfig)
    meetings: MeetingsConfig = field(default_factory=MeetingsConfig)
    vram: VRAMConfig = field(default_factory=VRAMConfig)


# --- Config directories ---

CONFIG_DIR = Path.home() / ".voice-stack"
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent.parent / "config" / "default.yaml"
USER_CONFIG = CONFIG_DIR / "config.yaml"
LOG_DIR = CONFIG_DIR / "logs"
MODEL_DIR = Path.home() / ".cache" / "voice-stack" / "models"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base dict."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _dict_to_dataclass(cls, data: dict):
    """Recursively convert a dict to a nested dataclass instance."""
    if not isinstance(data, dict):
        return data

    field_types = {f.name: f.type for f in cls.__dataclass_fields__.values()}
    kwargs = {}
    for key, value in data.items():
        if key not in field_types:
            continue
        ft = field_types[key]
        # Resolve string type annotations
        if isinstance(ft, str):
            ft = eval(ft, {**globals(), **{cls.__name__: cls}})
        # Handle Optional types
        origin = getattr(ft, "__origin__", None)
        if origin is type(None) or value is None:
            kwargs[key] = value
        elif hasattr(ft, "__dataclass_fields__") and isinstance(value, dict):
            kwargs[key] = _dict_to_dataclass(ft, value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(config_path: Optional[str] = None) -> VoiceStackConfig:
    """
    Load configuration with layered defaults.

    Priority: explicit path > user config > default config > dataclass defaults.
    """
    raw: dict = {}

    # Layer 1: Default config
    if DEFAULT_CONFIG.exists():
        with open(DEFAULT_CONFIG) as f:
            raw = yaml.safe_load(f) or {}

    # Layer 2: User config
    if USER_CONFIG.exists():
        with open(USER_CONFIG) as f:
            user = yaml.safe_load(f) or {}
            raw = _deep_merge(raw, user)

    # Layer 3: Explicit path
    if config_path:
        p = Path(config_path)
        if p.exists():
            with open(p) as f:
                explicit = yaml.safe_load(f) or {}
                raw = _deep_merge(raw, explicit)

    return _dict_to_dataclass(VoiceStackConfig, raw)


def load_config_raw(config_path: Optional[str] = None) -> dict:
    """Load config as raw dict (for backward compatibility with reference code)."""
    raw: dict = {}

    if DEFAULT_CONFIG.exists():
        with open(DEFAULT_CONFIG) as f:
            raw = yaml.safe_load(f) or {}

    if USER_CONFIG.exists():
        with open(USER_CONFIG) as f:
            user = yaml.safe_load(f) or {}
            raw = _deep_merge(raw, user)

    if config_path:
        p = Path(config_path)
        if p.exists():
            with open(p) as f:
                explicit = yaml.safe_load(f) or {}
                raw = _deep_merge(raw, explicit)

    return raw
