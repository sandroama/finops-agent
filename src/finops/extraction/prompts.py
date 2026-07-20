"""Prompt templates for structured signal extraction.

Phase 1: zero-shot prompt that elicits a strict JSON object matching the
ExtractionOutput Pydantic schema. Phase 2 will replace this with the LoRA-fine-
tuned model that doesn't need elaborate few-shot prompting.
"""

from __future__ import annotations

from finops.extraction.signal_schema import EventType, Sentiment

EVENT_TYPES = ", ".join(e.value for e in EventType)
SENTIMENTS = ", ".join(s.value for s in Sentiment)

SYSTEM_PROMPT = f"""You are a financial analyst extracting structured signals from text.

Output ONLY valid JSON matching this schema:

{{
  "source_id": string,
  "signals": [
    {{
      "ticker": string | null,
      "event_type": one of [{EVENT_TYPES}],
      "sentiment": one of [{SENTIMENTS}],
      "evidence": string  // verbatim quote from source
      "confidence": number between 0.0 and 1.0,
      "horizon": string | null  // e.g. "1-5 trading days"
    }}
  ]
}}

Rules:
- evidence MUST be a verbatim substring of the source passage. Do not paraphrase.
- If no signal is present, return {{"source_id": "<id>", "signals": []}}.
- Output ONLY the JSON object, no commentary, no markdown fences.
""".strip()


def user_prompt(passage: str, source_id: str) -> str:
    """Build the user prompt for one passage."""
    return f"source_id: {source_id}\n\npassage:\n{passage.strip()}"
