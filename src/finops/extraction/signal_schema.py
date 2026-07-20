"""Pydantic schemas for structured financial signal extraction.

These schemas define the JSON shape the LLM must produce. JSON validity
is one of the metrics tracked by the extraction eval — a model that
produces invalid JSON 30% of the time is worse than one that produces
valid JSON with slightly lower F1.
"""

from enum import StrEnum

from pydantic import BaseModel, Field


class EventType(StrEnum):
    """High-level event categories surfaced from financial text."""

    EARNINGS = "earnings"
    GUIDANCE_CHANGE = "guidance_change"
    MARGIN_PRESSURE = "margin_pressure"
    SUPPLY_CHAIN = "supply_chain"
    LITIGATION = "litigation"
    M_AND_A = "m_and_a"
    LEADERSHIP_CHANGE = "leadership_change"
    PRODUCT_LAUNCH = "product_launch"
    REGULATORY = "regulatory"
    OTHER = "other"


class Sentiment(StrEnum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class FinancialSignal(BaseModel):
    """A single structured signal extracted from a passage.

    The `evidence` field MUST be a verbatim quote from the source passage —
    this is what the citation-faithfulness eval (RQ2) checks against.
    """

    ticker: str | None = Field(None, description="Stock ticker symbol if identifiable, else null")
    event_type: EventType
    sentiment: Sentiment
    evidence: str = Field(..., description="Verbatim quote from source passage")
    confidence: float = Field(..., ge=0.0, le=1.0)
    horizon: str | None = Field(
        None, description="Expected impact horizon (e.g. '1-5 trading days')"
    )


class ExtractionOutput(BaseModel):
    """Top-level output of the extraction pipeline for one passage."""

    source_id: str
    signals: list[FinancialSignal] = Field(default_factory=list)
