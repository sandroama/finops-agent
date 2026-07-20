"""Smoke test: package imports cleanly.

This catches packaging mistakes (missing __init__, broken namespace) before
they bite during a real experiment.
"""


def test_top_level_import():
    import finops

    assert finops.__version__


def test_subpackages_importable():
    from finops import agent, api, evaluation, extraction, ingestion, llm_optimization, retrieval

    # silence "imported but unused"
    assert all([agent, api, evaluation, extraction, ingestion, llm_optimization, retrieval])


def test_core_modules_importable():
    """Phase-1 core modules must import without side effects."""
    from finops.evaluation.extraction_eval import evaluate, summary_table
    from finops.extraction.extract_signals import extract
    from finops.extraction.llm_backend import MockLLMBackend, get_backend
    from finops.ingestion.chunker import chunk_text
    from finops.retrieval.bm25_baseline import BM25Retriever, tokenize

    assert all(
        [
            evaluate,
            summary_table,
            extract,
            MockLLMBackend,
            get_backend,
            chunk_text,
            BM25Retriever,
            tokenize,
        ]
    )


def test_signal_schema_roundtrip():
    from finops.extraction.signal_schema import (
        EventType,
        FinancialSignal,
        Sentiment,
    )

    sig = FinancialSignal(
        ticker="AAPL",
        event_type=EventType.MARGIN_PRESSURE,
        sentiment=Sentiment.NEGATIVE,
        evidence="gross margin guidance declined",
        confidence=0.84,
    )
    dumped = sig.model_dump_json()
    parsed = FinancialSignal.model_validate_json(dumped)
    assert parsed.ticker == "AAPL"
    assert parsed.confidence == 0.84
