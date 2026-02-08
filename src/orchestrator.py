"""
Unified orchestrator for voice-stack.

Single control plane that manages all services, modes, VRAM, and agents.
Eliminates manual service management — one command to rule them all.

Usage:
    python -m src.cli up          # Start everything
    python -m src.cli conversation # Hands-free voice loop
    python -m src.cli meeting watch # Watch for Meetily exports
    python -m src.cli status      # What's running
    python -m src.cli down        # Shut it all down
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.shared.config import VoiceStackConfig

log = logging.getLogger("voice-stack.orchestrator")

# VRAM requirements by mode (MB)
MODE_VRAM: dict[str, int] = {
    "conversation": 6000,  # STT (~2GB) + TTS (~4GB)
    "meeting-batch": 3000,  # WhisperX (~2GB) + diarization (~1GB)
    "meeting-watch": 3000,
}


@dataclass
class ServiceStatus:
    """Current state of all voice-stack services."""

    ollama: bool = False
    ollama_model: str = ""
    stt_loaded: bool = False
    tts_loaded: bool = False
    wake_word_active: bool = False
    meeting_watcher: bool = False
    cuda_available: bool = False
    vram_free_mb: int = 0
    vram_total_mb: int = 0
    active_mode: Optional[str] = None
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "voice-stack status",
            "─" * 40,
            f"  CUDA:           {'yes' if self.cuda_available else 'NO'}",
            f"  VRAM:           {self.vram_free_mb}MB free / {self.vram_total_mb}MB total",
            f"  Ollama:         {'running' if self.ollama else 'DOWN'}"
            + (f" ({self.ollama_model})" if self.ollama_model else ""),
            f"  STT:            {'loaded' if self.stt_loaded else 'not loaded'}",
            f"  TTS:            {'loaded' if self.tts_loaded else 'not loaded'}",
            f"  Wake word:      {'active' if self.wake_word_active else 'inactive'}",
            f"  Meeting watch:  {'active' if self.meeting_watcher else 'inactive'}",
            f"  Active mode:    {self.active_mode or 'none'}",
        ]
        if self.warnings:
            lines.append("")
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return "\n".join(lines)


class Orchestrator:
    """
    Central controller for the entire voice-stack.

    Manages:
    - Service lifecycle (Ollama auto-start, model download)
    - VRAM budget enforcement
    - Mode switching (conversation, meeting, dictation)
    - Agent registry integration
    - Environment validation
    """

    def __init__(self, config: VoiceStackConfig):
        self.config = config
        self._active_mode: Optional[str] = None
        self._llm = None
        self._vram_monitor = None
        self._watcher = None
        self._voice_loop = None

    @property
    def active_mode(self) -> Optional[str]:
        return self._active_mode

    @active_mode.setter
    def active_mode(self, value):
        self._active_mode = value

    # ─── Service Management ──────────────────────────────────────────

    def check_ollama(self) -> bool:
        """Check if Ollama is reachable."""
        if self._llm is None:
            self._init_llm()
        return self._llm.is_available()

    def start_ollama(self):
        """Start Ollama daemon if not running."""
        if self.check_ollama():
            log.info("Ollama already running")
            return

        log.info("Starting Ollama...")
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Wait for startup
        for _ in range(10):
            time.sleep(1)
            if self.check_ollama():
                log.info("Ollama started")
                return

        log.warning("Ollama did not start in time")

    def ensure_ollama_model(self):
        """Pull the configured Ollama model if not present."""
        if self._llm is None:
            self._init_llm()

        if self._llm.is_available():
            return

        model = self.config.llm.model
        log.info(f"Pulling Ollama model: {model}")
        try:
            subprocess.run(
                ["ollama", "pull", model],
                check=True,
                capture_output=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            log.warning(f"Could not pull model: {e}")

    # ─── VRAM Management ─────────────────────────────────────────────

    def can_start_mode(self, mode: str) -> bool:
        """Check if there's enough VRAM for a mode."""
        if self._vram_monitor is None:
            self._init_vram_monitor()

        required = MODE_VRAM.get(mode, 0)
        available = self._vram_monitor.headroom()

        if available < required:
            log.warning(
                f"Insufficient VRAM for '{mode}': need {required}MB, "
                f"have {available}MB"
            )
            return False
        return True

    # ─── Mode Control ────────────────────────────────────────────────

    def up(self):
        """Start all core services (Ollama, model verification)."""
        log.info("Starting voice-stack...")

        # 1. Start Ollama
        self.start_ollama()

        # 2. Ensure model is pulled
        self.ensure_ollama_model()

        # 3. Environment check
        warnings = self.check_environment()
        for w in warnings:
            log.warning(w)

        log.info("voice-stack ready")

    def start_conversation(self, use_wake: bool = True):
        """Start Layer 1: hands-free voice conversation."""
        if not self.can_start_mode("conversation"):
            return

        self._active_mode = "conversation"

        from src.conversation.voice_loop import VoiceLoop, _create_stt, _create_tts
        from src.conversation.llm_bridge import OllamaBridge

        stt = _create_stt(self.config)
        tts = _create_tts(self.config)
        llm = OllamaBridge(self.config)

        self._voice_loop = VoiceLoop(config=self.config, stt=stt, tts=tts, llm=llm)
        self._voice_loop.run(use_wake=use_wake)

    def start_meeting_watch(self):
        """Start Layer 3: Meetily file watcher."""
        self._active_mode = "meeting-watch"

        from src.meetings.live_capture import MeetilyWatcher
        self._watcher = MeetilyWatcher(self.config)
        self._watcher.watch()

    def process_meeting(self, audio_path: str, diarize: bool = True, summarize: bool = True):
        """Process a single meeting recording."""
        self._active_mode = "meeting-batch"

        from src.conversation.llm_bridge import OllamaBridge
        from src.meetings.batch_process import BatchProcessor
        from src.meetings.export import MeetingExporter

        llm = OllamaBridge(self.config)
        exporter = MeetingExporter(self.config)
        processor = BatchProcessor(config=self.config, llm=llm, exporter=exporter)

        result = processor.process(audio_path, do_diarize=diarize, do_summary=summarize)
        llm.close()

        self._active_mode = None
        return result

    def shutdown(self):
        """Stop all active services."""
        log.info("Shutting down voice-stack...")
        self._active_mode = None

        if self._llm:
            self._llm.close()
            self._llm = None

        self._voice_loop = None
        self._watcher = None

    # ─── Status & Environment ────────────────────────────────────────

    def status(self) -> ServiceStatus:
        """Get current status of all services."""
        s = ServiceStatus()
        s.active_mode = self._active_mode

        # CUDA
        try:
            import torch
            s.cuda_available = torch.cuda.is_available()
            if s.cuda_available:
                props = torch.cuda.get_device_properties(0)
                total = (getattr(props, "total_memory", None) or getattr(props, "total_mem", 0)) / (1024**2)
                reserved = torch.cuda.memory_reserved(0) / (1024**2)
                s.vram_total_mb = round(total)
                s.vram_free_mb = round(total - reserved)
        except ImportError:
            pass

        # Ollama
        try:
            if self._llm is None:
                self._init_llm()
            s.ollama = self._llm.is_available()
            s.ollama_model = self.config.llm.model
        except Exception:
            pass

        # Mode-specific
        s.stt_loaded = self._voice_loop is not None
        s.wake_word_active = (
            self._active_mode == "conversation"
            and self._voice_loop is not None
        )
        s.meeting_watcher = self._watcher is not None

        s.warnings = self.check_environment()
        return s

    def check_environment(self) -> list[str]:
        """Check for missing environment variables and services."""
        warnings = []

        if not os.environ.get("HF_TOKEN"):
            warnings.append(
                "HF_TOKEN not set — speaker diarization will be skipped. "
                "Set: export HF_TOKEN=your_huggingface_token"
            )

        try:
            subprocess.run(
                ["ollama", "--version"],
                capture_output=True,
                timeout=5,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            warnings.append(
                "Ollama not found — LLM features unavailable. "
                "Install: curl -fsSL https://ollama.com/install.sh | sh"
            )

        return warnings

    def ensure_models(self, download: bool = False):
        """Check model cache, optionally download missing models."""
        from src.shared.config import MODEL_DIR
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        if download:
            log.info("Downloading models...")
            try:
                subprocess.run(
                    ["bash", str(Path(__file__).parent.parent / "scripts" / "download-models.sh")],
                    check=True,
                )
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                log.warning(f"Model download failed: {e}")

    # ─── Private ─────────────────────────────────────────────────────

    def _init_llm(self):
        from src.conversation.llm_bridge import OllamaBridge
        self._llm = OllamaBridge(self.config)

    def _init_vram_monitor(self):
        from src.shared.vram_monitor import VRAMMonitor
        self._vram_monitor = VRAMMonitor(budget_mb=self.config.vram.budget_mb)
