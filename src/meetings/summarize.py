"""
Meeting transcript summarization.

Implements Summarizer protocol (DIP). Extracts decisions, action items,
open questions, and next steps.

SRP: Only handles summarization logic, delegates to LLM engine.
"""

from __future__ import annotations

from typing import Optional

from src.shared.config import VoiceStackConfig
from src.shared.protocols import LLMEngine


class MeetingSummarizer:
    """Summarize meeting transcripts via injected LLM engine."""

    def __init__(self, config: VoiceStackConfig, llm: LLMEngine):
        self.config = config
        self.llm = llm
        self.template = config.meetings.summary.template

    def summarize(self, transcript: str, template: Optional[str] = None) -> str:
        """Generate full meeting summary."""
        t = template or self.template
        prompt = f"{t}\n\n---\nTRANSCRIPT:\n{transcript}"
        return self.llm.generate(prompt, system="You are a meeting summarization assistant.")

    def extract_action_items(self, transcript: str) -> str:
        """Extract only action items from transcript."""
        template = (
            "Extract all action items from this meeting transcript. "
            "For each, identify: the task, the owner (if mentioned), "
            "and any deadline. Format as a Markdown checklist.\n"
            "If no action items found, say 'No action items identified.'"
        )
        prompt = f"{template}\n\n---\nTRANSCRIPT:\n{transcript}"
        return self.llm.generate(prompt, system="You are a meeting summarization assistant.")

    def extract_decisions(self, transcript: str) -> str:
        """Extract only decisions made during the meeting."""
        template = (
            "Extract all decisions made in this meeting transcript. "
            "For each decision, note what was decided and any context. "
            "Format as a numbered Markdown list.\n"
            "If no clear decisions, say 'No explicit decisions identified.'"
        )
        prompt = f"{template}\n\n---\nTRANSCRIPT:\n{transcript}"
        return self.llm.generate(prompt, system="You are a meeting summarization assistant.")

    def generate_followup_email(self, transcript: str) -> str:
        """Generate a follow-up email from meeting transcript."""
        template = (
            "Based on this meeting transcript, draft a brief follow-up email. "
            "Include: meeting topic, key outcomes, action items with owners, "
            "and next meeting date if mentioned. "
            "Tone: professional, concise. No greeting/closing — just the body."
        )
        prompt = f"{template}\n\n---\nTRANSCRIPT:\n{transcript}"
        return self.llm.generate(prompt, system="You are a meeting summarization assistant.")

    def close(self):
        if hasattr(self.llm, "close"):
            self.llm.close()
