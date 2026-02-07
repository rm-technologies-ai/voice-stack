"""
Unified CLI for voice-stack.

Single command to control the entire voice infrastructure.

Usage:
    python -m src.cli up                          # Start Ollama + pull models
    python -m src.cli status                      # Show what's running
    python -m src.cli conversation                # Start voice loop
    python -m src.cli conversation --no-wake      # Voice loop without wake word
    python -m src.cli meeting process FILE        # Process a recording
    python -m src.cli meeting watch               # Watch Meetily exports
    python -m src.cli meeting process FILE --no-diarize --no-summary
    python -m src.cli agents                      # List registered agents
    python -m src.cli commands                    # List voice commands
    python -m src.cli down                        # Shut everything down

Shorthand (if installed as package):
    cortex up
    cortex conversation
    cortex meeting process /path/to/file.wav
"""

import argparse
import logging
import sys

from rich.console import Console
from rich.table import Table

from src.shared.config import load_config
from src.orchestrator import Orchestrator

console = Console()


def cmd_up(orch: Orchestrator, args):
    """Start all core services."""
    console.print("[bold green]Starting voice-stack...[/bold green]")
    orch.up()
    status = orch.status()
    console.print(status.summary())


def cmd_down(orch: Orchestrator, args):
    """Shut everything down."""
    orch.shutdown()
    console.print("[yellow]voice-stack shut down.[/yellow]")


def cmd_status(orch: Orchestrator, args):
    """Show current status."""
    status = orch.status()
    console.print(status.summary())


def cmd_conversation(orch: Orchestrator, args):
    """Start hands-free voice conversation."""
    console.print("[bold green]Starting conversation mode...[/bold green]")

    # Auto-start Ollama if needed
    if not orch.check_ollama():
        console.print("[dim]Starting Ollama...[/dim]")
        orch.start_ollama()

    orch.start_conversation(use_wake=not args.no_wake)


def cmd_meeting(orch: Orchestrator, args):
    """Meeting subcommands."""
    if args.meeting_action == "process":
        if not args.file:
            console.print("[red]Usage: cortex meeting process FILE[/red]")
            sys.exit(1)

        console.print(f"[bold green]Processing: {args.file}[/bold green]")

        # Auto-start Ollama
        if not orch.check_ollama():
            console.print("[dim]Starting Ollama...[/dim]")
            orch.start_ollama()

        result = orch.process_meeting(
            args.file,
            diarize=not args.no_diarize,
            summarize=not args.no_summary,
        )
        console.print(f"\n[bold green]Output: {result}[/bold green]")

    elif args.meeting_action == "watch":
        console.print("[bold green]Starting Meetily watcher...[/bold green]")
        orch.start_meeting_watch()

    else:
        console.print("[red]Usage: cortex meeting {process|watch}[/red]")


def cmd_agents(orch: Orchestrator, args):
    """List registered agents."""
    from src.shared.decorators import Registry

    reg = Registry.instance()
    agents = reg.list_agents()

    if not agents:
        console.print("[dim]No agents registered.[/dim]")
        return

    table = Table(title="Registered Agents")
    table.add_column("Name", style="cyan")
    table.add_column("Wake Word", style="green")
    table.add_column("Role", style="yellow")

    for name in agents:
        meta = reg.agents[name]
        table.add_row(name, meta.get("wake_word", ""), meta.get("role", "agent"))

    console.print(table)


def cmd_commands(orch: Orchestrator, args):
    """List registered voice commands."""
    from src.shared.decorators import Registry

    reg = Registry.instance()
    cmds = reg.list_commands()

    if not cmds:
        console.print("[dim]No voice commands registered.[/dim]")
        return

    table = Table(title="Voice Commands")
    table.add_column("Trigger", style="cyan")
    table.add_column("Handler", style="green")

    for trigger in cmds:
        handler = reg.commands[trigger]
        table.add_row(trigger, handler.__name__)

    console.print(table)


def cmd_env(orch: Orchestrator, args):
    """Check environment readiness."""
    console.print("[bold]Environment check:[/bold]")
    warnings = orch.check_environment()
    if warnings:
        for w in warnings:
            console.print(f"  [yellow]WARNING:[/yellow] {w}")
    else:
        console.print("  [green]All checks passed.[/green]")


def main():
    parser = argparse.ArgumentParser(
        prog="cortex",
        description="CORTEX Voice Intelligence — unified control",
    )
    parser.add_argument("--config", type=str, help="Path to config.yaml")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    subparsers = parser.add_subparsers(dest="command")

    # up
    subparsers.add_parser("up", help="Start all core services")

    # down
    subparsers.add_parser("down", help="Shut everything down")

    # status
    subparsers.add_parser("status", help="Show current status")

    # conversation
    convo = subparsers.add_parser("conversation", help="Start voice conversation")
    convo.add_argument("--no-wake", action="store_true", help="Disable wake word")

    # meeting
    meeting = subparsers.add_parser("meeting", help="Meeting transcription")
    meeting.add_argument("meeting_action", choices=["process", "watch"], help="Action")
    meeting.add_argument("file", nargs="?", help="Audio file path (for process)")
    meeting.add_argument("--no-diarize", action="store_true", help="Skip diarization")
    meeting.add_argument("--no-summary", action="store_true", help="Skip summarization")

    # agents
    subparsers.add_parser("agents", help="List registered agents")

    # commands
    subparsers.add_parser("commands", help="List voice commands")

    # env
    subparsers.add_parser("env", help="Check environment readiness")

    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(name)s: %(message)s")
    else:
        logging.basicConfig(level=logging.WARNING)

    if not args.command:
        parser.print_help()
        sys.exit(0)

    config = load_config(args.config)
    orch = Orchestrator(config)

    dispatch = {
        "up": cmd_up,
        "down": cmd_down,
        "status": cmd_status,
        "conversation": cmd_conversation,
        "meeting": cmd_meeting,
        "agents": cmd_agents,
        "commands": cmd_commands,
        "env": cmd_env,
    }

    handler = dispatch.get(args.command)
    if handler:
        try:
            handler(orch, args)
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted.[/yellow]")
            orch.shutdown()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
