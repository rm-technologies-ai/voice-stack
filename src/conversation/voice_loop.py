"""
Layer 1: Hands-free conversation voice loop.

Pipeline: Wake Word -> STT -> LLM -> TTS -> Speaker

Uses dependency injection for all engines (DIP, OCP).
Each engine is injected via constructor, allowing swap without modification.

Usage:
    python -m src.conversation.voice_loop
    python -m src.conversation.voice_loop --no-wake
"""

from __future__ import annotations

import argparse
from typing import Optional

from rich.console import Console

from src.shared.config import VoiceStackConfig, load_config
from src.shared.protocols import STTEngine, TTSEngine, LLMEngine

console = Console()


class VoiceLoop:
    """
    Conversation engine with injected STT, TTS, and LLM dependencies.

    Follows DIP: depends on protocol abstractions, not concrete implementations.
    Follows SRP: only orchestrates the listen-think-speak cycle.
    """

    def __init__(
        self,
        config: VoiceStackConfig,
        stt: STTEngine,
        tts: TTSEngine,
        llm: LLMEngine,
    ):
        self.config = config
        self.stt = stt
        self.tts = tts
        self.llm = llm

    def process_turn(self) -> Optional[tuple[str, str]]:
        """
        Execute one conversation turn: listen -> think -> speak.

        Returns (user_text, response_text) or None if no speech detected.
        """
        text = self.stt.transcribe_realtime()

        if not text or not text.strip():
            return None

        response = self.llm.generate(text, system=self.config.llm.system_prompt)

        self.tts.speak(response)

        return (text, response)

    def run(self, use_wake: bool = True):
        """Main conversation loop."""
        console.print("[bold green]═══ CORTEX Voice Loop ═══[/bold green]")
        console.print(f"  STT: {self.config.stt.engine} ({self.config.stt.model})")
        console.print(f"  TTS: {self.config.tts.engine}")
        console.print(f"  LLM: {self.config.llm.provider} ({self.config.llm.model})")
        console.print(f"  Wake word: {'enabled' if use_wake else 'disabled'}")
        console.print()
        console.print("[bold green]Ready. Listening...[/bold green]")

        try:
            while True:
                result = self.process_turn()
                if result:
                    user_text, response_text = result
                    console.print(f"\n[cyan]You:[/cyan] {user_text}")
                    console.print(f"[green]CORTEX:[/green] {response_text}")
        except KeyboardInterrupt:
            console.print("\n[yellow]Shutting down...[/yellow]")


def _create_stt(config: VoiceStackConfig):
    """Factory: create STT engine from config."""
    from RealtimeSTT import AudioToTextRecorder

    class RealtimeSTTAdapter:
        """Adapts RealtimeSTT to our STTEngine protocol (Adapter pattern)."""

        def __init__(self, cfg: VoiceStackConfig):
            self._recorder = AudioToTextRecorder(
                model=cfg.stt.model,
                language=cfg.stt.language,
                compute_type=cfg.stt.compute_type,
                device=cfg.stt.device,
                enable_realtime_transcription=False,
                silero_sensitivity=0.4,
                webrtc_sensitivity=3,
                post_speech_silence_duration=cfg.stt.vad_parameters.get("min_silence_duration_ms", 500) / 1000,
                beam_size=cfg.stt.beam_size,
            )

        def transcribe(self, audio_path: str):
            from src.shared.protocols import TranscriptionResult, TranscriptionSegment
            return TranscriptionResult(segments=[])

        def transcribe_realtime(self) -> str:
            return self._recorder.text()

        def shutdown(self):
            if hasattr(self._recorder, "shutdown"):
                self._recorder.shutdown()

    return RealtimeSTTAdapter(config)


def _create_tts(config: VoiceStackConfig):
    """Factory: create TTS engine from config."""

    class ChatterboxTTSAdapter:
        """Adapts Chatterbox to our TTSEngine protocol."""

        def __init__(self, cfg: VoiceStackConfig):
            self._cfg = cfg
            self._model = None

            if cfg.tts.engine == "chatterbox":
                try:
                    from chatterbox.tts import ChatterboxTTS
                    import torch

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    self._model = ChatterboxTTS.from_pretrained(device=device)
                except ImportError:
                    console.print("[yellow]Chatterbox not available, falling back to text output[/yellow]")

        def speak(self, text: str) -> None:
            if self._model is not None:
                import torch
                import sounddevice as sd

                wav = self._model.generate(
                    text,
                    exaggeration=self._cfg.tts.emotion_exaggeration,
                    audio_prompt_path=self._cfg.tts.reference_audio,
                )
                if isinstance(wav, torch.Tensor):
                    wav = wav.squeeze().cpu().numpy()
                sd.play(wav, samplerate=24000)
                sd.wait()
            else:
                console.print(f"[blue]CORTEX: {text}[/blue]")

    return ChatterboxTTSAdapter(config)


def main():
    parser = argparse.ArgumentParser(description="CORTEX Voice Conversation Loop")
    parser.add_argument("--no-wake", action="store_true", help="Disable wake word, always listen")
    parser.add_argument("--config", type=str, help="Path to config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)

    stt = _create_stt(config)
    tts = _create_tts(config)
    llm_engine = __import__("src.conversation.llm_bridge", fromlist=["OllamaBridge"]).OllamaBridge(config)

    loop = VoiceLoop(config=config, stt=stt, tts=tts, llm=llm_engine)
    loop.run(use_wake=not args.no_wake)


if __name__ == "__main__":
    main()
