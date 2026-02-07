"""
SOLID abstractions for voice-stack engines.

Defines Protocol-based interfaces so implementations can be swapped
without modifying consumers (Dependency Inversion Principle).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generator, Protocol, runtime_checkable


@dataclass(frozen=True)
class TranscriptionSegment:
    """A single transcription segment with timing and speaker info."""

    text: str
    start: float = 0.0
    end: float = 0.0
    speaker: str = ""


@dataclass(frozen=True)
class TranscriptionResult:
    """Full transcription output."""

    segments: list[TranscriptionSegment]
    language: str = "en"

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments).strip()


@runtime_checkable
class STTEngine(Protocol):
    """Speech-to-text engine interface (ISP: transcription only)."""

    def transcribe(self, audio_path: str) -> TranscriptionResult: ...

    def transcribe_realtime(self) -> str:
        """Blocking call that records from mic and returns text."""
        ...


@runtime_checkable
class TTSEngine(Protocol):
    """Text-to-speech engine interface (ISP: synthesis only)."""

    def speak(self, text: str) -> None: ...


@runtime_checkable
class LLMEngine(Protocol):
    """LLM engine interface (ISP: generation only)."""

    def generate(self, prompt: str, system: str = "") -> str: ...

    def stream(self, prompt: str, system: str = "") -> Generator[str, None, None]: ...

    def is_available(self) -> bool: ...


@runtime_checkable
class WakeWordEngine(Protocol):
    """Wake word detection interface."""

    def start(self, on_wake: callable) -> None: ...

    def stop(self) -> None: ...


@runtime_checkable
class Exporter(Protocol):
    """Meeting notes export interface."""

    def export(
        self,
        transcript: str,
        summary: str,
        source_file: str,
        **kwargs,
    ) -> str:
        """Export meeting notes, return path to created file."""
        ...


@runtime_checkable
class Summarizer(Protocol):
    """Meeting summarization interface."""

    def summarize(self, transcript: str) -> str: ...

    def extract_action_items(self, transcript: str) -> str: ...
