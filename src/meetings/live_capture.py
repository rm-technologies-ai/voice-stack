"""
Layer 3: Live meeting capture integration with Meetily.

Meetily runs as a native Windows app. This module provides:
- File watcher for Meetily export directory
- Auto-trigger batch processing on new exports

SRP: Only watches for files and delegates to BatchProcessor.

Usage:
    python -m src.meetings.live_capture
    python -m src.meetings.live_capture --once
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from rich.console import Console

from src.shared.config import VoiceStackConfig, load_config

console = Console()


class MeetilyWatcher:
    """Watch Meetily export directory for new transcripts/recordings."""

    def __init__(self, config: VoiceStackConfig):
        self.config = config
        self.export_dir = Path(config.meetings.meetily_export_dir)
        self.processed_marker_dir = Path.home() / ".voice-stack" / "meetily-processed"
        self.processed_marker_dir.mkdir(parents=True, exist_ok=True)

    def _is_processed(self, filepath: Path) -> bool:
        """Check if file has already been processed."""
        marker = self.processed_marker_dir / f"{filepath.stem}.done"
        return marker.exists()

    def _mark_processed(self, filepath: Path):
        """Mark file as processed."""
        marker = self.processed_marker_dir / f"{filepath.stem}.done"
        marker.touch()

    def get_unprocessed(self) -> list[Path]:
        """Find audio/transcript files not yet processed."""
        if not self.export_dir.exists():
            return []

        extensions = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac"}
        all_files = [
            f for f in self.export_dir.rglob("*")
            if f.suffix.lower() in extensions and not self._is_processed(f)
        ]
        return sorted(all_files, key=lambda f: f.stat().st_mtime)

    def process_file(self, filepath: Path):
        """Run batch_process pipeline on a single file."""
        from src.conversation.llm_bridge import OllamaBridge
        from src.meetings.batch_process import BatchProcessor
        from src.meetings.export import MeetingExporter

        console.print(f"\n[bold cyan]Processing: {filepath.name}[/bold cyan]")
        try:
            llm = OllamaBridge(self.config)
            exporter = MeetingExporter(self.config)
            processor = BatchProcessor(config=self.config, llm=llm, exporter=exporter)

            output = processor.process(str(filepath), do_diarize=True, do_summary=True)
            self._mark_processed(filepath)
            console.print(f"[green]Done: {output}[/green]")

            llm.close()
        except Exception as e:
            console.print(f"[red]Failed: {e}[/red]")

    def watch(self, poll_interval_s: int = 30):
        """Continuously watch for new files."""
        console.print("[bold green]═══ Meetily Watcher ═══[/bold green]")
        console.print(f"  Watching: {self.export_dir}")
        console.print(f"  Poll interval: {poll_interval_s}s")
        console.print("  Ctrl+C to stop\n")

        if not self.export_dir.exists():
            console.print(f"[yellow]Warning: {self.export_dir} does not exist yet.[/yellow]")

        try:
            while True:
                unprocessed = self.get_unprocessed()
                if unprocessed:
                    console.print(f"[cyan]Found {len(unprocessed)} new file(s)[/cyan]")
                    for f in unprocessed:
                        self.process_file(f)
                time.sleep(poll_interval_s)
        except KeyboardInterrupt:
            console.print("\n[yellow]Watcher stopped.[/yellow]")

    def process_existing(self):
        """Process all unprocessed files and exit."""
        unprocessed = self.get_unprocessed()
        if not unprocessed:
            console.print("[dim]No unprocessed files found.[/dim]")
            return

        console.print(f"[cyan]Processing {len(unprocessed)} file(s)...[/cyan]")
        for f in unprocessed:
            self.process_file(f)


def main():
    parser = argparse.ArgumentParser(description="Meetily export watcher")
    parser.add_argument("--once", action="store_true", help="Process existing files and exit")
    parser.add_argument("--poll", type=int, default=30, help="Poll interval in seconds")
    parser.add_argument("--config", type=str, help="Path to config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    watcher = MeetilyWatcher(config)

    if args.once:
        watcher.process_existing()
    else:
        watcher.watch(poll_interval_s=args.poll)


if __name__ == "__main__":
    main()
