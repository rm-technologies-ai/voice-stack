"""
Model management: download, cache, and verify voice-stack models.

Centralizes model paths and VRAM requirements (SRP).
"""

from pathlib import Path
from typing import Optional

from src.shared.config import MODEL_DIR, load_config as _load_config, load_config_raw


# Known model VRAM requirements (MB)
MODEL_VRAM: dict[str, int] = {
    "faster-whisper-tiny.en": 500,
    "faster-whisper-base.en": 700,
    "faster-whisper-small.en": 1200,
    "faster-whisper-medium.en": 2000,
    "faster-whisper-large-v3": 3500,
    "chatterbox-turbo": 4000,
    "pyannote-diarization": 1000,
    "silero-vad": 0,  # CPU only
}


def get_model_path(model_name: str) -> Path:
    """Return the cache path for a model."""
    return MODEL_DIR / model_name


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists, create if needed."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_vram() -> dict:
    """Quick VRAM status check (no monitor instance needed)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"allocated_mb": 0, "reserved_mb": 0, "free_mb": 0, "total_mb": 0}

        props = torch.cuda.get_device_properties(0)
        total = (getattr(props, "total_memory", None) or getattr(props, "total_mem", 0)) / (1024**2)
        allocated = torch.cuda.memory_allocated(0) / (1024**2)
        reserved = torch.cuda.memory_reserved(0) / (1024**2)
        return {
            "allocated_mb": round(allocated),
            "reserved_mb": round(reserved),
            "free_mb": round(total - reserved),
            "total_mb": round(total),
        }
    except ImportError:
        return {"allocated_mb": 0, "reserved_mb": 0, "free_mb": 0, "total_mb": 0}


def load_config(config_path: Optional[str] = None):
    """Load config as raw dict (backward compat for reference scripts)."""
    return load_config_raw(config_path)
