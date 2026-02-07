"""
Layer 3: Meeting transcription batch processing.

Pipeline: Audio file -> WhisperX (transcribe) -> Pyannote (diarize) -> LLM (summarize) -> Export

Uses DIP: LLM engine and Exporter are injected, not hardcoded.
Uses SRP: This module orchestrates the pipeline, delegates to specialized components.

Usage:
    python -m src.meetings.batch_process /path/to/meeting.wav
    python -m src.meetings.batch_process /path/to/meeting.wav --no-diarize
    python -m src.meetings.batch_process /path/to/meeting.wav --no-summary
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console

from src.shared.config import VoiceStackConfig, load_config
from src.shared.protocols import LLMEngine, Exporter

console = Console()


def _fmt_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_transcript(
    segments: list[dict],
    include_speakers: bool = True,
    include_timestamps: bool = True,
) -> str:
    """Format transcript segments into readable Markdown."""
    lines = []
    current_speaker = None

    for segment in segments:
        text = segment.get("text", "").strip()
        if not text:
            continue

        speaker = segment.get("speaker", "Unknown")
        start = segment.get("start", 0)
        end = segment.get("end", 0)

        parts = []
        if include_timestamps:
            parts.append(f"[{_fmt_time(start)} → {_fmt_time(end)}]")

        if include_speakers and speaker != current_speaker:
            parts.append(f"**{speaker}**:")
            current_speaker = speaker

        parts.append(text)
        lines.append(" ".join(parts))

    return "\n\n".join(lines)


class BatchProcessor:
    """
    Orchestrates the meeting batch processing pipeline.

    DIP: LLM and Exporter are injected as dependencies.
    SRP: Only orchestrates, delegates transcription/diarization/export.
    """

    def __init__(
        self,
        config: VoiceStackConfig,
        llm: LLMEngine,
        exporter: Exporter,
    ):
        self.config = config
        self.llm = llm
        self.exporter = exporter

    def transcribe(self, audio_path: str) -> dict:
        """Transcribe audio with WhisperX."""
        import whisperx
        import torch

        wx_config = self.config.meetings.whisperx
        device = "cuda" if torch.cuda.is_available() else "cpu"

        console.print(f"[dim]Loading WhisperX model: {wx_config.model}[/dim]")
        model = whisperx.load_model(wx_config.model, device, compute_type=wx_config.compute_type)

        console.print("[dim]Transcribing...[/dim]")
        audio = whisperx.load_audio(audio_path)
        result = model.transcribe(audio, batch_size=wx_config.batch_size)

        console.print("[dim]Aligning timestamps...[/dim]")
        align_model, metadata = whisperx.load_align_model(
            language_code=result["language"], device=device
        )
        result = whisperx.align(
            result["segments"], align_model, metadata, audio, device,
            return_char_alignments=False,
        )

        del model
        torch.cuda.empty_cache()
        return result

    def diarize(self, result: dict, audio_path: str) -> dict:
        """Add speaker labels via Pyannote diarization."""
        import whisperx
        import os

        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            console.print("[yellow]Warning: HF_TOKEN not set. Skipping diarization.[/yellow]")
            return result

        console.print("[dim]Running speaker diarization...[/dim]")
        wx_config = self.config.meetings.whisperx

        diarize_kwargs = {}
        if wx_config.min_speakers:
            diarize_kwargs["min_speakers"] = wx_config.min_speakers
        if wx_config.max_speakers:
            diarize_kwargs["max_speakers"] = wx_config.max_speakers

        diarize_model = whisperx.DiarizationPipeline(use_auth_token=hf_token, device="cuda")
        diarize_segments = diarize_model(audio_path, **diarize_kwargs)
        return whisperx.assign_word_speakers(diarize_segments, result)

    def format_transcript(self, segments: list[dict]) -> str:
        """Format segments into markdown transcript."""
        return format_transcript(
            segments,
            include_speakers=self.config.meetings.export.include_speakers,
            include_timestamps=self.config.meetings.export.include_timestamps,
        )

    def summarize(self, transcript: str) -> str:
        """Summarize transcript via LLM."""
        template = self.config.meetings.summary.template
        prompt = f"{template}\n\n---\nTRANSCRIPT:\n{transcript}"
        return self.llm.generate(prompt, system="You are a meeting summarization assistant.")

    def export(self, audio_path: str, transcript: str, summary: str) -> str:
        """Export meeting notes to file."""
        return self.exporter.export(
            transcript=transcript,
            summary=summary,
            source_file=audio_path,
        )

    def process(self, audio_path: str, do_diarize: bool = True, do_summary: bool = True) -> str:
        """Full pipeline: transcribe -> diarize -> summarize -> export."""
        console.print("[bold green]═══ Meeting Processing ═══[/bold green]")
        console.print(f"  Audio: {audio_path}")
        console.print()

        result = self.transcribe(audio_path)
        segment_count = len(result.get("segments", []))
        console.print(f"  [green]Transcribed: {segment_count} segments[/green]")

        if do_diarize:
            result = self.diarize(result, audio_path)
            speakers = set(s.get("speaker", "?") for s in result.get("segments", []))
            console.print(f"  [green]Diarized: {len(speakers)} speakers[/green]")

        transcript = self.format_transcript(result.get("segments", []))

        summary = ""
        if do_summary:
            summary = self.summarize(transcript)
            if summary:
                console.print("  [green]Summary generated[/green]")

        output_file = self.export(audio_path, transcript, summary)
        console.print(f"\n  [bold green]Exported: {output_file}[/bold green]")
        return output_file


def main():
    parser = argparse.ArgumentParser(description="Process meeting recording")
    parser.add_argument("audio", help="Path to audio file (WAV, MP3, etc.)")
    parser.add_argument("--no-diarize", action="store_true", help="Skip speaker diarization")
    parser.add_argument("--no-summary", action="store_true", help="Skip LLM summarization")
    parser.add_argument("--config", type=str, help="Path to config.yaml")
    args = parser.parse_args()

    if not Path(args.audio).exists():
        console.print(f"[red]File not found: {args.audio}[/red]")
        sys.exit(1)

    config = load_config(args.config)

    from src.conversation.llm_bridge import OllamaBridge
    from src.meetings.export import MeetingExporter

    llm = OllamaBridge(config)
    exporter = MeetingExporter(config)

    processor = BatchProcessor(config=config, llm=llm, exporter=exporter)
    processor.process(
        args.audio,
        do_diarize=not args.no_diarize,
        do_summary=not args.no_summary,
    )

    llm.close()


if __name__ == "__main__":
    main()
