"""
LLM bridge for Ollama.

Supports blocking and streaming responses. Implements LLMEngine protocol (DIP).
Used by conversation loop and meeting summarization.
"""

from __future__ import annotations

import json as _json
from typing import Generator, Optional

import httpx

from src.shared.config import VoiceStackConfig


class OllamaBridge:
    """Ollama LLM client with blocking and streaming support."""

    def __init__(self, config: VoiceStackConfig):
        self.base_url = config.llm.base_url
        self.model = config.llm.model
        self.system_prompt = config.llm.system_prompt
        self.timeout = config.conversation.ollama_timeout_s
        self._client = httpx.Client(timeout=self.timeout)

    def generate(self, prompt: str, system: str = "") -> str:
        """Blocking generation. Returns full response text."""
        try:
            resp = self._client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "system": system or self.system_prompt,
                    "stream": False,
                },
            )
            resp.raise_for_status()
            return resp.json()["response"].strip()
        except httpx.TimeoutException:
            return "[LLM timeout — Ollama may be loading model]"
        except Exception as e:
            return f"[LLM error: {e}]"

    def stream(self, prompt: str, system: str = "") -> Generator[str, None, None]:
        """Streaming generation. Yields text chunks as they arrive."""
        try:
            with self._client.stream(
                "POST",
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "system": system or self.system_prompt,
                    "stream": True,
                },
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line:
                        data = _json.loads(line)
                        token = data.get("response", "")
                        if token:
                            yield token
                        if data.get("done"):
                            break
        except Exception as e:
            yield f"[LLM error: {e}]"

    def clean_dictation(self, raw_text: str) -> str:
        """Post-process raw STT output into clean text."""
        system = (
            "You are a text cleanup assistant. You receive raw speech-to-text output. "
            "Fix punctuation, capitalization, and remove filler words (um, uh, like, you know). "
            "Return ONLY the cleaned text. No explanation. No quotes. No preamble."
        )
        return self.generate(raw_text, system=system)

    def summarize_meeting(self, transcript: str, template: str) -> str:
        """Summarize a meeting transcript using provided template."""
        prompt = f"{template}\n\n---\nTRANSCRIPT:\n{transcript}"
        return self.generate(prompt, system="You are a meeting summarization assistant.")

    def is_available(self) -> bool:
        """Check if Ollama is reachable and model is loaded."""
        try:
            resp = self._client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            return self.model in models or any(self.model in m for m in models)
        except Exception:
            return False

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
