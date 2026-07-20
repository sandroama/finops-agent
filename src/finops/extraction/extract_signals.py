"""Structured signal extraction with retry-on-invalid-JSON.

Workflow:
    1. Build prompt from passage
    2. Call backend
    3. Parse + validate against Pydantic schema
    4. On parse failure, retry up to N times with a corrective system message

JSON-validity rate (fraction of passages that produce a parseable response on
the first try) is one of the RQ1 metrics — see docs/research_questions.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from loguru import logger
from pydantic import ValidationError

from finops.extraction.llm_backend import LLMBackend
from finops.extraction.prompts import SYSTEM_PROMPT, user_prompt
from finops.extraction.signal_schema import ExtractionOutput


@dataclass
class ExtractionResult:
    """Wraps the parsed output plus diagnostics for the eval harness."""

    output: ExtractionOutput
    raw_response: str
    backend: str
    model: str
    json_valid_first_try: bool
    retries: int


def _strip_fences(text: str) -> str:
    """Remove markdown code fences if the model added them despite instructions."""
    s = text.strip()
    if s.startswith("```"):
        # remove ```json or ``` opener
        s = s.split("\n", 1)[-1]
        if s.endswith("```"):
            s = s[: -len("```")]
    return s.strip()


def _try_parse(raw: str) -> ExtractionOutput | None:
    """Best-effort parse + Pydantic validation."""
    try:
        data = json.loads(_strip_fences(raw))
    except json.JSONDecodeError:
        return None
    try:
        return ExtractionOutput.model_validate(data)
    except ValidationError:
        return None


def extract(
    passage: str,
    source_id: str,
    backend: LLMBackend,
    *,
    max_retries: int = 2,
) -> ExtractionResult:
    """Extract structured signals from a single passage.

    Args:
        passage: input text (typically one Chunk)
        source_id: identifier for the chunk (used in returned JSON)
        backend: an LLMBackend implementation
        max_retries: how many corrective retries on invalid JSON

    Returns:
        ExtractionResult with the parsed output (or empty on total failure)
    """
    sys_prompt = SYSTEM_PROMPT
    usr_prompt = user_prompt(passage, source_id)

    response = backend.complete(sys_prompt, usr_prompt)
    parsed = _try_parse(response.text)
    json_valid_first = parsed is not None
    retries = 0
    last_raw = response.text

    while parsed is None and retries < max_retries:
        retries += 1
        logger.warning(f"Invalid JSON on retry {retries} for {source_id}; correcting.")
        corrective = (
            sys_prompt + "\n\nYour previous response was not valid JSON. "
            "Output only the JSON object. No prose, no markdown, no commentary."
        )
        response = backend.complete(corrective, usr_prompt)
        last_raw = response.text
        parsed = _try_parse(response.text)

    if parsed is None:
        logger.error(f"Extraction failed after {retries} retries for {source_id}.")
        parsed = ExtractionOutput(source_id=source_id, signals=[])

    # Guarantee the source_id matches what we asked for
    if parsed.source_id != source_id:
        parsed = parsed.model_copy(update={"source_id": source_id})

    return ExtractionResult(
        output=parsed,
        raw_response=last_raw,
        backend=response.backend,
        model=response.model,
        json_valid_first_try=json_valid_first,
        retries=retries,
    )
