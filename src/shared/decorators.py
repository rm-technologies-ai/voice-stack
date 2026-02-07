"""
Decorator framework for voice-stack.

Provides declarative wiring so users issue minimal commands to control
the entire voice infrastructure across all interaction patterns:

  Human → Computer:   @voice_command("what time")
  Computer → Human:   @with_fallback(tts_fallback)
  Agent → Human:      @agent(name="cortex", wake_word="hey cortex")
  Agent → Agent:      @on_message(from_agent="transcriber")

Usage:
    from src.shared.decorators import voice_command, agent, pipeline

    @voice_command("summarize meeting")
    def summarize(text):
        return llm.generate(f"Summarize: {text}")

    @agent(name="scribe", wake_word="hey scribe")
    class ScribeAgent:
        @on_message(from_agent="cortex")
        def handle(self, msg):
            self.export(msg)
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable, Optional

log = logging.getLogger("voice-stack.decorators")


class Registry:
    """
    Singleton registry for voice commands, agents, pipelines, and message handlers.

    Central nervous system of the decorator framework — all decorators
    register their targets here for the orchestrator to discover.
    """

    _instance: Optional[Registry] = None

    def __init__(self):
        self.commands: dict[str, Callable] = {}
        self.agents: dict[str, dict[str, Any]] = {}
        self.pipelines: dict[str, Callable] = {}
        self._message_handlers: dict[str, list[dict]] = {}

    @classmethod
    def instance(cls) -> Registry:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def reset(self):
        """Clear all registrations (for testing)."""
        self.commands.clear()
        self.agents.clear()
        self.pipelines.clear()
        self._message_handlers.clear()

    # ─── Commands ─────────────────────────────────────────────────────

    def register_command(self, trigger: str, handler: Callable):
        self.commands[trigger] = handler
        log.debug(f"Registered voice command: '{trigger}'")

    def match_command(self, text: str) -> Optional[Callable]:
        """Find a command whose trigger phrase appears in the text."""
        text_lower = text.lower()
        for trigger, handler in self.commands.items():
            if trigger.lower() in text_lower:
                return handler
        return None

    def list_commands(self) -> list[str]:
        return list(self.commands.keys())

    # ─── Agents ───────────────────────────────────────────────────────

    def register_agent(self, name: str, cls: type, **kwargs):
        self.agents[name] = {"class": cls, "instance": None, **kwargs}
        log.debug(f"Registered agent: '{name}'")

    def list_agents(self) -> list[str]:
        return list(self.agents.keys())

    def get_agent_instance(self, name: str) -> Any:
        meta = self.agents.get(name)
        if meta is None:
            return None
        if meta["instance"] is None:
            meta["instance"] = meta["class"]()
        return meta["instance"]

    # ─── Pipelines ────────────────────────────────────────────────────

    def register_pipeline(self, mode: str, handler: Callable):
        self.pipelines[mode] = handler
        log.debug(f"Registered pipeline: '{mode}'")

    def get_pipeline(self, mode: str) -> Optional[Callable]:
        return self.pipelines.get(mode)

    # ─── Message Bus (Agent ↔ Agent) ──────────────────────────────────

    def register_message_handler(self, agent_name: str, from_agent: str, handler: Callable):
        key = agent_name
        if key not in self._message_handlers:
            self._message_handlers[key] = []
        self._message_handlers[key].append({
            "from_agent": from_agent,
            "handler": handler,
        })

    def get_message_handlers(self, agent_name: str, from_agent: str = "*") -> list[Callable]:
        entries = self._message_handlers.get(agent_name, [])
        return [
            e["handler"]
            for e in entries
            if e["from_agent"] == from_agent or e["from_agent"] == "*"
        ]

    def dispatch_message(self, from_agent: str, to_agent: str, message: Any):
        """Send a message from one agent to another."""
        instance = self.get_agent_instance(to_agent)
        if instance is None:
            log.warning(f"Agent '{to_agent}' not found for message dispatch")
            return

        entries = self._message_handlers.get(to_agent, [])
        for entry in entries:
            if entry["from_agent"] in (from_agent, "*"):
                try:
                    entry["handler"](instance, message)
                except Exception as e:
                    log.error(f"Message handler error in '{to_agent}': {e}")

    def broadcast_message(self, from_agent: str, message: Any):
        """Send a message from one agent to ALL agents with wildcard handlers."""
        for agent_name in list(self.agents.keys()):
            entries = self._message_handlers.get(agent_name, [])
            for entry in entries:
                if entry["from_agent"] == "*":
                    instance = self.get_agent_instance(agent_name)
                    if instance:
                        try:
                            entry["handler"](instance, message)
                        except Exception as e:
                            log.error(f"Broadcast handler error in '{agent_name}': {e}")


# ─── Decorators ──────────────────────────────────────────────────────────────


def voice_command(trigger: str):
    """
    Register a function as a voice command handler.

    Human → Computer pattern. The function is called when the trigger
    phrase is detected in speech input.

    Usage:
        @voice_command("what time is it")
        def tell_time(text):
            return datetime.now().strftime("%I:%M %p")
    """
    def decorator(func: Callable) -> Callable:
        Registry.instance().register_command(trigger, func)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper
    return decorator


def agent(name: str, wake_word: str = "", role: str = "agent", **extra):
    """
    Register a class as a voice agent.

    Agents can communicate Human ↔ Agent and Agent ↔ Agent.

    Usage:
        @agent(name="cortex", wake_word="hey cortex", role="assistant")
        class CortexAgent:
            def respond(self, text):
                return llm.generate(text)
    """
    def decorator(cls: type) -> type:
        Registry.instance().register_agent(
            name, cls, wake_word=wake_word, role=role, **extra,
        )
        # Scan for @on_message handlers
        for attr_name in dir(cls):
            attr = getattr(cls, attr_name, None)
            if callable(attr) and hasattr(attr, "_on_message_from"):
                Registry.instance().register_message_handler(
                    name, attr._on_message_from, attr,
                )
        return cls
    return decorator


def on_message(from_agent: str = "*"):
    """
    Mark a method as a message handler for agent-to-agent communication.

    Usage:
        @agent(name="logger")
        class LoggerAgent:
            @on_message(from_agent="cortex")
            def log_it(self, message):
                print(f"Cortex said: {message}")
    """
    def decorator(func: Callable) -> Callable:
        func._on_message_from = from_agent
        return func
    return decorator


def requires_vram(mb: int, monitor=None):
    """
    Gate a function on available VRAM.

    Prevents OOM by checking GPU headroom before execution.

    Usage:
        @requires_vram(4000)
        def load_chatterbox():
            return ChatterboxTTS.from_pretrained(device="cuda")
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            mon = monitor
            if mon is None:
                try:
                    from src.shared.vram_monitor import VRAMMonitor
                    mon = VRAMMonitor()
                except Exception:
                    return func(*args, **kwargs)

            if mon.headroom() >= mb:
                return func(*args, **kwargs)
            else:
                log.warning(
                    f"Insufficient VRAM for {func.__name__}: "
                    f"need {mb}MB, have {mon.headroom()}MB"
                )
                return None
        return wrapper
    return decorator


def ensure_service(name: str, check: Callable = None, start: Callable = None, retries: int = 3):
    """
    Ensure a service is running before executing the decorated function.

    Auto-starts the service if it's down.

    Usage:
        @ensure_service("ollama", check=check_ollama, start=start_ollama)
        def query_llm(prompt):
            return llm.generate(prompt)
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if check and check():
                return func(*args, **kwargs)

            if start:
                for attempt in range(retries):
                    log.info(f"Starting {name} (attempt {attempt + 1}/{retries})...")
                    start()
                    if check and check():
                        return func(*args, **kwargs)

            log.error(f"Service '{name}' unavailable after {retries} attempts")
            return None
        return wrapper
    return decorator


def with_fallback(fallback_fn: Callable, on_none: bool = False):
    """
    Provide a fallback if the primary function fails or returns None.

    Graceful degradation for hardware-dependent operations.

    Usage:
        @with_fallback(lambda text: print(f"[TTS unavailable] {text}"))
        def speak(text):
            tts_model.generate(text)
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                result = func(*args, **kwargs)
                if on_none and result is None:
                    return fallback_fn(*args, **kwargs)
                return result
            except Exception as e:
                log.warning(f"{func.__name__} failed ({e}), using fallback")
                return fallback_fn(*args, **kwargs)
        return wrapper
    return decorator


def pipeline(mode: str):
    """
    Register a function as a named pipeline.

    Pipelines define the full processing flow for a mode
    (conversation, dictation, meeting).

    Usage:
        @pipeline(mode="conversation")
        def conversation_flow(text):
            response = llm.generate(text)
            tts.speak(response)
            return response
    """
    def decorator(func: Callable) -> Callable:
        Registry.instance().register_pipeline(mode, func)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper
    return decorator
