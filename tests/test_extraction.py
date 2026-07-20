"""Extraction pipeline tests — uses the deterministic MockLLMBackend."""

from finops.evaluation.extraction_eval import (
    evaluate,
    evidence_in_source,
    label_distribution,
)
from finops.extraction.extract_signals import extract
from finops.extraction.llm_backend import MockLLMBackend
from finops.extraction.signal_schema import (
    EventType,
    ExtractionOutput,
    FinancialSignal,
    Sentiment,
)

SAMPLE_TEXT = "Apple lowered its gross margin guidance for Q4 due to higher input costs."


def test_mock_backend_returns_valid_json():
    backend = MockLLMBackend()
    result = extract(SAMPLE_TEXT, "test_id", backend)
    assert result.json_valid_first_try is True
    assert result.retries == 0
    assert result.output.source_id == "test_id"


def test_mock_backend_picks_event_type():
    backend = MockLLMBackend()
    result = extract(SAMPLE_TEXT, "t", backend)
    assert len(result.output.signals) == 1
    sig = result.output.signals[0]
    assert sig.event_type in (EventType.MARGIN_PRESSURE, EventType.GUIDANCE_CHANGE)


def test_mock_backend_negative_sentiment_on_lowered():
    backend = MockLLMBackend()
    result = extract(SAMPLE_TEXT, "t", backend)
    assert result.output.signals[0].sentiment == Sentiment.NEGATIVE


def test_evidence_in_source_substring_match():
    sig = FinancialSignal(
        ticker="AAPL",
        event_type=EventType.MARGIN_PRESSURE,
        sentiment=Sentiment.NEGATIVE,
        evidence="gross margin guidance",
        confidence=0.5,
    )
    assert evidence_in_source(sig, "Apple lowered its gross margin guidance.") is True
    assert evidence_in_source(sig, "Unrelated text.") is False


def test_evaluate_perfect_predictions():
    backend = MockLLMBackend()
    sources = [SAMPLE_TEXT]
    results = [extract(SAMPLE_TEXT, "t", backend)]
    gold = [
        ExtractionOutput(
            source_id="t",
            signals=[
                FinancialSignal(
                    ticker="AAPL",
                    event_type=results[0].output.signals[0].event_type,
                    sentiment=results[0].output.signals[0].sentiment,
                    evidence=SAMPLE_TEXT,
                    confidence=0.9,
                )
            ],
        )
    ]
    m = evaluate(results, gold, sources)
    assert m.n_examples == 1
    assert m.json_validity_rate == 1.0
    assert m.event_type_f1 > 0.0
    assert m.sentiment_f1 > 0.0


def test_label_distribution_counts_event_types():
    backend = MockLLMBackend()
    results = [
        extract("Apple lowered margin guidance.", "a", backend),
        extract("Microsoft announced an acquisition deal.", "b", backend),
    ]
    dist = label_distribution(results)
    assert sum(dist.values()) == 2
