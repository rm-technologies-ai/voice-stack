"""Tests for meeting summarizer (TDD — mocked LLM)."""

import pytest
from unittest.mock import MagicMock

from src.shared.config import VoiceStackConfig
from src.shared.protocols import Summarizer
from src.meetings.summarize import MeetingSummarizer


class TestMeetingSummarizerInit:
    def test_init_from_config(self):
        cfg = VoiceStackConfig()
        llm = MagicMock()
        summarizer = MeetingSummarizer(cfg, llm=llm)
        assert summarizer.llm is llm

    def test_satisfies_summarizer_protocol(self):
        cfg = VoiceStackConfig()
        llm = MagicMock()
        summarizer = MeetingSummarizer(cfg, llm=llm)
        assert isinstance(summarizer, Summarizer)

    def test_uses_config_template(self):
        cfg = VoiceStackConfig()
        cfg.meetings.summary.template = "Custom template: summarize this."
        llm = MagicMock()
        summarizer = MeetingSummarizer(cfg, llm=llm)
        assert "Custom template" in summarizer.template


class TestMeetingSummarizerOperations:
    def test_summarize_calls_llm(self):
        cfg = VoiceStackConfig()
        llm = MagicMock()
        llm.generate.return_value = "Summary: The team decided to ship on Friday."

        summarizer = MeetingSummarizer(cfg, llm=llm)
        result = summarizer.summarize("Alice: Let's ship Friday. Bob: Agreed.")

        llm.generate.assert_called_once()
        assert "ship" in result.lower() or "Friday" in result

    def test_summarize_passes_template(self):
        cfg = VoiceStackConfig()
        cfg.meetings.summary.template = "CUSTOM: {transcript}"
        llm = MagicMock()
        llm.generate.return_value = "ok"

        summarizer = MeetingSummarizer(cfg, llm=llm)
        summarizer.summarize("test transcript")

        call_args = llm.generate.call_args
        prompt = call_args[0][0] if call_args[0] else call_args[1].get("prompt", "")
        assert "CUSTOM" in prompt or "test transcript" in prompt

    def test_extract_action_items(self):
        cfg = VoiceStackConfig()
        llm = MagicMock()
        llm.generate.return_value = "- [ ] Alice to send report by Monday"

        summarizer = MeetingSummarizer(cfg, llm=llm)
        result = summarizer.extract_action_items("Alice said she'd send the report.")

        assert "Alice" in result

    def test_extract_decisions(self):
        cfg = VoiceStackConfig()
        llm = MagicMock()
        llm.generate.return_value = "1. Ship on Friday"

        summarizer = MeetingSummarizer(cfg, llm=llm)
        result = summarizer.extract_decisions("We decided to ship Friday.")

        llm.generate.assert_called_once()
        assert "Ship" in result or "Friday" in result

    def test_generate_followup_email(self):
        cfg = VoiceStackConfig()
        llm = MagicMock()
        llm.generate.return_value = "We discussed the Q1 roadmap..."

        summarizer = MeetingSummarizer(cfg, llm=llm)
        result = summarizer.generate_followup_email("Long transcript here")

        assert len(result) > 0
        llm.generate.assert_called_once()

    def test_custom_template_override(self):
        cfg = VoiceStackConfig()
        llm = MagicMock()
        llm.generate.return_value = "result"

        summarizer = MeetingSummarizer(cfg, llm=llm)
        summarizer.summarize("transcript", template="Override template")

        call_args = llm.generate.call_args
        prompt = str(call_args)
        assert "Override" in prompt
