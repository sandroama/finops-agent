"""Curated example passages for the demo.

Realistic-style language from earnings calls, 10-Ks, press releases, and
support tickets — covering the event taxonomy in `signal_schema.py`. All
synthetic; no proprietary text.

Used by:
    * dashboard/app.py preset selector
    * scripts/run_extraction_smoke.py to seed offline runs
    * tests as a stable fixture
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from finops.extraction.signal_schema import EventType, Sentiment


@dataclass(frozen=True)
class Preset:
    """A labeled example for the demo and the eval harness."""

    label: str  # short title shown in the UI dropdown
    persona: str  # "earnings_call" | "10k" | "news" | "support_ticket"
    text: str
    expected_event: EventType
    expected_sentiment: Sentiment
    expected_ticker: str | None


PRESETS: Sequence[Preset] = (
    Preset(
        label="AAPL — margin guidance lowered (Q4)",
        persona="earnings_call",
        text=(
            "Apple Inc. reported revenue of $94.1 billion, modestly ahead of consensus. "
            "However, management lowered its gross margin guidance for Q4 to 36.0–37.0% "
            "from a prior 38.0–38.5% range, citing elevated input costs and an "
            "unfavorable foreign-exchange impact. CFO Luca Maestri added that margin "
            "pressure is likely to persist through the holiday quarter, although the "
            "team continues to expect operating leverage in the Services segment."
        ),
        expected_event=EventType.MARGIN_PRESSURE,
        expected_sentiment=Sentiment.NEGATIVE,
        expected_ticker="AAPL",
    ),
    Preset(
        label="MSFT — revenue guidance raised on cloud strength",
        persona="earnings_call",
        text=(
            "Microsoft Corp. raised its revenue guidance for fiscal Q3 to a range of "
            "$67.0–68.0 billion, up from a prior $65.5–66.5 billion. Management cited "
            "broad-based strength across Azure, Microsoft 365 Commercial, and Copilot "
            "attach across enterprise segments. Capital expenditures will accelerate "
            "in the second half to support AI-related infrastructure buildout."
        ),
        expected_event=EventType.GUIDANCE_CHANGE,
        expected_sentiment=Sentiment.POSITIVE,
        expected_ticker="MSFT",
    ),
    Preset(
        label="NVDA — supply-chain risk on advanced packaging",
        persona="10k",
        text=(
            "NVIDIA disclosed in its most recent 10-Q that GPU shipment volumes in the "
            "second half may be constrained by limited capacity at a key supplier of "
            "advanced packaging services. The company is engaging additional partners "
            "but expects packaging supply to remain a meaningful bottleneck for the "
            "Hopper and Blackwell platforms through year-end."
        ),
        expected_event=EventType.SUPPLY_CHAIN,
        expected_sentiment=Sentiment.NEGATIVE,
        expected_ticker="NVDA",
    ),
    Preset(
        label="GOOGL — antitrust litigation update",
        persona="news",
        text=(
            "Alphabet Inc. faces an updated antitrust complaint focused on default "
            "search-engine placement on third-party browsers. The complaint references "
            "previously disclosed agreements but seeks expanded remedies including "
            "structural separation. Google said it intends to defend the case "
            "vigorously and noted that prior similar matters have not materially "
            "affected results."
        ),
        expected_event=EventType.LITIGATION,
        expected_sentiment=Sentiment.NEGATIVE,
        expected_ticker="GOOGL",
    ),
    Preset(
        label="META — AI infrastructure leadership change",
        persona="news",
        text=(
            "Meta Platforms announced that the head of its AI Infrastructure team is "
            "stepping down at the end of the quarter to pursue an external opportunity. "
            "Meta indicated an internal successor has been named to ensure continuity "
            "of execution against its multi-year capital plan. Investors had been "
            "monitoring leadership stability ahead of an uptick in capex."
        ),
        expected_event=EventType.LEADERSHIP_CHANGE,
        expected_sentiment=Sentiment.NEUTRAL,
        expected_ticker="META",
    ),
    Preset(
        label="AMZN — new product launch (logistics tier)",
        persona="news",
        text=(
            "Amazon announced the launch of an enhanced same-day delivery tier in 12 "
            "additional metropolitan markets, supported by upgrades to its robotic "
            "fulfillment fleet. The expansion targets higher-density urban customers "
            "and is positioned as additive to the Prime member proposition."
        ),
        expected_event=EventType.PRODUCT_LAUNCH,
        expected_sentiment=Sentiment.POSITIVE,
        expected_ticker="AMZN",
    ),
    Preset(
        label="JPMC — disputed-transaction support ticket",
        persona="support_ticket",
        text=(
            "Customer reports a $412.55 charge from MERCHANT_X dated 2026-04-21 that "
            "does not match any authorized purchase. Customer states they were in a "
            "different city at the time. Account flagged for fraud review under "
            "Regulation E procedures; provisional credit pending investigation outcome."
        ),
        expected_event=EventType.REGULATORY,
        expected_sentiment=Sentiment.NEGATIVE,
        expected_ticker=None,
    ),
    Preset(
        label="MSFT — pending acquisition (cybersecurity vendor)",
        persona="news",
        text=(
            "Microsoft Corp. announced an agreement to acquire a privately held "
            "cloud-security firm for an undisclosed sum, subject to customary closing "
            "conditions. The acquisition is expected to extend Microsoft Defender's "
            "coverage in identity-aware threat detection."
        ),
        expected_event=EventType.M_AND_A,
        expected_sentiment=Sentiment.POSITIVE,
        expected_ticker="MSFT",
    ),
)


def get_preset(label: str) -> Preset:
    for p in PRESETS:
        if p.label == label:
            return p
    raise KeyError(f"Unknown preset: {label!r}")


def labels() -> list[str]:
    return [p.label for p in PRESETS]
