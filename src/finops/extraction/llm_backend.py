"""LLM backend abstraction.

Three backends share one interface so the rest of the project doesn't care
which one is wired up:

    MockLLMBackend       — deterministic, schema-valid fake responses for
                           offline development and CI. Always available.
    OpenAIBackend        — uses OPENAI_API_KEY. Fast iteration.
    AnthropicBackend     — uses ANTHROPIC_API_KEY. Best at JSON-mode reliability.

Phase 2+ will add `HFLocalBackend` for the LoRA-fine-tuned model.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    model: str
    backend: str


class LLMBackend(ABC):
    """Common interface every backend must implement."""

    @abstractmethod
    def complete(self, system: str, user: str, *, max_tokens: int = 512) -> LLMResponse: ...


class MockLLMBackend(LLMBackend):
    """Deterministic fake backend. Returns schema-valid JSON keyed off the prompt.

    Useful for:
        * CI (no API keys needed)
        * Offline development
        * Smoke-testing the eval harness without burning API credits

    The response is constructed by simple keyword rules over the user prompt.
    Not realistic — but realistic *enough* to exercise the full pipeline.
    """

    KEYWORD_TO_EVENT = [
        ("margin", "margin_pressure"),
        ("guidance", "guidance_change"),
        ("supply", "supply_chain"),
        ("litigation", "litigation"),
        ("acquir", "m_and_a"),
        ("merger", "m_and_a"),
        ("ceo", "leadership_change"),
        ("launch", "product_launch"),
        ("regulator", "regulatory"),
        ("earnings", "earnings"),
    ]

    NEGATIVE_HINTS = ("declined", "decrease", "loss", "miss", "lower", "concern", "risk")
    POSITIVE_HINTS = ("growth", "increase", "beat", "raise", "expand", "strong")

    def complete(self, system: str, user: str, *, max_tokens: int = 512) -> LLMResponse:
        text = user.lower()

        event = "other"
        for kw, ev in self.KEYWORD_TO_EVENT:
            if kw in text:
                event = ev
                break

        if any(h in text for h in self.NEGATIVE_HINTS):
            sentiment = "negative"
        elif any(h in text for h in self.POSITIVE_HINTS):
            sentiment = "positive"
        else:
            sentiment = "neutral"

        ticker_match = re.search(r"\b([A-Z]{2,5})\b", user)
        ticker = ticker_match.group(1) if ticker_match else None

        # Pick a plausible 'evidence' span: the first sentence with a hint word
        evidence = self._pick_evidence(user) or user[:200].strip()

        payload = {
            "source_id": "mock",
            "signals": [
                {
                    "ticker": ticker,
                    "event_type": event,
                    "sentiment": sentiment,
                    "evidence": evidence,
                    "confidence": 0.55,
                    "horizon": None,
                }
            ],
        }
        return LLMResponse(
            text=json.dumps(payload),
            model="mock-deterministic-v1",
            backend="mock",
        )

    @staticmethod
    def _pick_evidence(user: str) -> str | None:
        sentences = re.split(r"(?<=[.!?])\s+", user)
        hints = MockLLMBackend.NEGATIVE_HINTS + MockLLMBackend.POSITIVE_HINTS
        for s in sentences:
            sl = s.lower()
            if any(h in sl for h in hints):
                return s.strip()
        return None


class OpenAIBackend(LLMBackend):
    """OpenAI Chat Completions backend. Requires OPENAI_API_KEY."""

    def __init__(self, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("openai package missing — install via pyproject extras.") from e
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set in environment.")
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def complete(self, system: str, user: str, *, max_tokens: int = 512) -> LLMResponse:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            model=self._model,
            backend="openai",
        )


class AnthropicBackend(LLMBackend):
    """Anthropic Messages backend. Requires ANTHROPIC_API_KEY."""

    def __init__(self, model: str = "claude-haiku-4-5-20251001"):
        try:
            from anthropic import Anthropic
        except ImportError as e:
            raise ImportError("anthropic package missing — install via pyproject extras.") from e
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set in environment.")
        self._client = Anthropic(api_key=api_key)
        self._model = model

    def complete(self, system: str, user: str, *, max_tokens: int = 512) -> LLMResponse:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            temperature=0.1,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in resp.content if hasattr(b, "text"))
        return LLMResponse(text=text, model=self._model, backend="anthropic")


def get_backend(name: str = "mock") -> LLMBackend:
    """Factory used by configs/CLI. Defaults to mock for offline-first dev."""
    name = name.lower()
    if name == "mock":
        return MockLLMBackend()
    if name == "openai":
        return OpenAIBackend()
    if name == "anthropic":
        return AnthropicBackend()
    raise ValueError(f"Unknown LLM backend: {name!r}. Use mock | openai | anthropic.")
