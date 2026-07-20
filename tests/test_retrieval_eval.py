"""Tests for retrieval_eval metrics on the BM25 baseline."""

from finops.evaluation.retrieval_eval import RetrievalExample, evaluate_retriever
from finops.ingestion.chunker import chunk_text
from finops.retrieval.bm25_baseline import BM25Retriever


def _build():
    sources = [
        ("AAPL_margins", "Apple lowered its gross margin guidance for the upcoming quarter."),
        ("MSFT_partnership", "Microsoft announced a major cloud-services partnership today."),
        ("NVDA_supply", "Nvidia reported supply-chain delays affecting GPU shipments."),
    ]
    chunks = []
    for sid, text in sources:
        chunks.extend(chunk_text(text, source_id=sid))
    return BM25Retriever.from_chunks(chunks), {c.source_id: c.chunk_id for c in chunks}


def test_recall_and_mrr_match_expected():
    retriever, ids_by_source = _build()
    examples = [
        RetrievalExample(
            query="margin guidance",
            relevant_chunk_ids=frozenset({ids_by_source["AAPL_margins"]}),
        ),
        RetrievalExample(
            query="supply chain delays",
            relevant_chunk_ids=frozenset({ids_by_source["NVDA_supply"]}),
        ),
        RetrievalExample(
            query="cloud partnership",
            relevant_chunk_ids=frozenset({ids_by_source["MSFT_partnership"]}),
        ),
    ]
    metrics = evaluate_retriever(retriever, examples, top_k=3)
    assert metrics.n_examples == 3
    assert metrics.recall_at_k == 1.0
    assert metrics.hit_at_k == 1.0
    assert metrics.mrr > 0.9


def test_empty_gold_examples_do_not_deflate_metrics():
    """Regression: unscoreable examples (empty gold set) used to stay in the
    denominator while being skipped from the numerators, deflating every metric."""
    retriever, ids_by_source = _build()
    examples = [
        RetrievalExample(
            query="margin guidance",
            relevant_chunk_ids=frozenset({ids_by_source["AAPL_margins"]}),
        ),
        RetrievalExample(query="no gold labels", relevant_chunk_ids=frozenset()),
    ]
    metrics = evaluate_retriever(retriever, examples, top_k=3)
    assert metrics.n_examples == 1  # unscoreable example excluded, not zero-scored
    assert metrics.recall_at_k == 1.0
    assert metrics.hit_at_k == 1.0


def test_zero_relevant_returns_zero_metrics():
    retriever, _ = _build()
    examples = [
        RetrievalExample(query="totally unrelated", relevant_chunk_ids=frozenset({"missing"}))
    ]
    metrics = evaluate_retriever(retriever, examples, top_k=3)
    assert metrics.n_examples == 1
    assert metrics.recall_at_k == 0.0
    assert metrics.hit_at_k == 0.0
    assert metrics.mrr == 0.0
