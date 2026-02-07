"""Tests for decorator framework (TDD — written before implementation)."""

import pytest
from unittest.mock import MagicMock, patch, AsyncMock

from src.shared.decorators import (
    voice_command,
    agent,
    requires_vram,
    ensure_service,
    with_fallback,
    pipeline,
    on_message,
    Registry,
)


# ─── Registry ────────────────────────────────────────────────────────────────


class TestRegistry:
    def test_singleton(self):
        r1 = Registry.instance()
        r2 = Registry.instance()
        assert r1 is r2

    def test_reset(self):
        r = Registry.instance()
        r.reset()
        assert len(r.commands) == 0
        assert len(r.agents) == 0
        assert len(r.pipelines) == 0

    def test_register_command(self):
        r = Registry.instance()
        r.reset()

        @voice_command("hello")
        def say_hello(text):
            return "Hi!"

        assert "hello" in r.commands
        assert r.commands["hello"](None) == "Hi!"

    def test_register_multiple_commands(self):
        r = Registry.instance()
        r.reset()

        @voice_command("time")
        def tell_time(text):
            return "3pm"

        @voice_command("weather")
        def tell_weather(text):
            return "Sunny"

        assert len(r.commands) == 2

    def test_register_agent(self):
        r = Registry.instance()
        r.reset()

        @agent(name="cortex", wake_word="hey cortex")
        class CortexAgent:
            def handle(self, text):
                return "response"

        assert "cortex" in r.agents
        meta = r.agents["cortex"]
        assert meta["wake_word"] == "hey cortex"

    def test_register_pipeline(self):
        r = Registry.instance()
        r.reset()

        @pipeline(mode="conversation")
        def convo_pipeline(text):
            return text.upper()

        assert "conversation" in r.pipelines

    def test_list_commands(self):
        r = Registry.instance()
        r.reset()

        @voice_command("alpha")
        def cmd_a(text):
            return "a"

        @voice_command("beta")
        def cmd_b(text):
            return "b"

        names = r.list_commands()
        assert "alpha" in names
        assert "beta" in names

    def test_list_agents(self):
        r = Registry.instance()
        r.reset()

        @agent(name="bot1")
        class Bot1:
            pass

        @agent(name="bot2")
        class Bot2:
            pass

        names = r.list_agents()
        assert "bot1" in names
        assert "bot2" in names


# ─── @voice_command ──────────────────────────────────────────────────────────


class TestVoiceCommand:
    def test_decorated_function_still_callable(self):
        r = Registry.instance()
        r.reset()

        @voice_command("greet")
        def greet(text):
            return f"Hello, {text}!"

        assert greet("world") == "Hello, world!"

    def test_command_with_pattern_matching(self):
        r = Registry.instance()
        r.reset()

        @voice_command("what time")
        def tell_time(text):
            return "noon"

        match = r.match_command("what time is it right now")
        assert match is not None
        assert match("") == "noon"

    def test_no_match_returns_none(self):
        r = Registry.instance()
        r.reset()

        @voice_command("hello")
        def say_hi(text):
            return "hi"

        assert r.match_command("goodbye world") is None

    def test_command_receives_full_text(self):
        r = Registry.instance()
        r.reset()
        received = {}

        @voice_command("search for")
        def search(text):
            received["text"] = text
            return "found"

        handler = r.match_command("search for python decorators")
        handler("search for python decorators")
        assert received["text"] == "search for python decorators"


# ─── @agent ──────────────────────────────────────────────────────────────────


class TestAgentDecorator:
    def test_agent_class_preserved(self):
        r = Registry.instance()
        r.reset()

        @agent(name="test_agent")
        class TestAgent:
            def respond(self, text):
                return "ok"

        instance = TestAgent()
        assert instance.respond("hi") == "ok"

    def test_agent_metadata_stored(self):
        r = Registry.instance()
        r.reset()

        @agent(name="smart", wake_word="hey smart", role="assistant")
        class SmartAgent:
            pass

        meta = r.agents["smart"]
        assert meta["wake_word"] == "hey smart"
        assert meta["role"] == "assistant"

    def test_agent_default_role(self):
        r = Registry.instance()
        r.reset()

        @agent(name="basic")
        class BasicAgent:
            pass

        meta = r.agents["basic"]
        assert meta["role"] == "agent"


# ─── @requires_vram ─────────────────────────────────────────────────────────


class TestRequiresVRAM:
    def test_allows_when_sufficient(self):
        mock_monitor = MagicMock()
        mock_monitor.headroom.return_value = 5000

        @requires_vram(2000, monitor=mock_monitor)
        def load_model():
            return "loaded"

        assert load_model() == "loaded"

    def test_blocks_when_insufficient(self):
        mock_monitor = MagicMock()
        mock_monitor.headroom.return_value = 500

        @requires_vram(4000, monitor=mock_monitor)
        def load_big_model():
            return "loaded"

        result = load_big_model()
        assert result is None or "insufficient" in str(result).lower()

    def test_passes_without_monitor(self):
        @requires_vram(4000)
        def load_model():
            return "loaded"

        # Without monitor, should allow by default
        assert load_model() == "loaded"


# ─── @ensure_service ────────────────────────────────────────────────────────


class TestEnsureService:
    def test_runs_function_when_service_up(self):
        checker = MagicMock(return_value=True)
        starter = MagicMock()

        @ensure_service("ollama", check=checker, start=starter)
        def use_llm():
            return "generated"

        assert use_llm() == "generated"
        starter.assert_not_called()

    def test_starts_service_when_down(self):
        call_count = {"n": 0}

        def checker():
            call_count["n"] += 1
            return call_count["n"] > 1  # Down first, then up

        starter = MagicMock()

        @ensure_service("ollama", check=checker, start=starter)
        def use_llm():
            return "generated"

        result = use_llm()
        assert result == "generated"
        starter.assert_called_once()

    def test_fails_gracefully_if_start_fails(self):
        checker = MagicMock(return_value=False)
        starter = MagicMock()

        @ensure_service("ollama", check=checker, start=starter, retries=1)
        def use_llm():
            return "generated"

        result = use_llm()
        assert result is None or "unavailable" in str(result).lower()


# ─── @with_fallback ─────────────────────────────────────────────────────────


class TestWithFallback:
    def test_uses_primary_when_works(self):
        @with_fallback(lambda text: "fallback")
        def primary(text):
            return f"primary: {text}"

        assert primary("test") == "primary: test"

    def test_uses_fallback_on_exception(self):
        @with_fallback(lambda text: "fallback response")
        def primary(text):
            raise RuntimeError("GPU OOM")

        assert primary("test") == "fallback response"

    def test_uses_fallback_on_none(self):
        @with_fallback(lambda text: "fallback", on_none=True)
        def primary(text):
            return None

        assert primary("test") == "fallback"


# ─── @pipeline ───────────────────────────────────────────────────────────────


class TestPipeline:
    def test_pipeline_registered(self):
        r = Registry.instance()
        r.reset()

        @pipeline(mode="dictation")
        def dict_pipe(text):
            return text.lower()

        assert "dictation" in r.pipelines

    def test_pipeline_callable(self):
        r = Registry.instance()
        r.reset()

        @pipeline(mode="test_mode")
        def test_pipe(text):
            return text.upper()

        assert test_pipe("hello") == "HELLO"

    def test_get_pipeline(self):
        r = Registry.instance()
        r.reset()

        @pipeline(mode="echo")
        def echo_pipe(text):
            return text

        pipe = r.get_pipeline("echo")
        assert pipe("hi") == "hi"


# ─── @on_message (agent-to-agent) ────────────────────────────────────────────


class TestOnMessage:
    def test_message_handler_registered(self):
        r = Registry.instance()
        r.reset()

        @agent(name="listener")
        class ListenerAgent:
            @on_message(from_agent="speaker")
            def handle(self, message):
                return f"got: {message}"

        assert "listener" in r.agents
        handlers = r.get_message_handlers("listener", from_agent="speaker")
        assert len(handlers) >= 1

    def test_message_dispatch(self):
        r = Registry.instance()
        r.reset()
        received = []

        @agent(name="receiver")
        class ReceiverAgent:
            @on_message(from_agent="sender")
            def on_data(self, message):
                received.append(message)
                return f"ack: {message}"

        r.dispatch_message(from_agent="sender", to_agent="receiver", message="hello")
        assert "hello" in received

    def test_message_to_nonexistent_agent(self):
        r = Registry.instance()
        r.reset()
        # Should not raise
        r.dispatch_message(from_agent="x", to_agent="nonexistent", message="test")

    def test_broadcast_message(self):
        r = Registry.instance()
        r.reset()
        results = []

        @agent(name="bot_a")
        class BotA:
            @on_message(from_agent="*")
            def handle(self, msg):
                results.append(("a", msg))

        @agent(name="bot_b")
        class BotB:
            @on_message(from_agent="*")
            def handle(self, msg):
                results.append(("b", msg))

        r.broadcast_message(from_agent="announcer", message="alert")
        assert len(results) == 2
