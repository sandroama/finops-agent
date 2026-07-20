"""Tests for hybrid (BM25 + dense) retrieval. Real models — slow on first run."""

import pytest

from finops.ingestion.chunker import chunk_text


@pytest.fixture(scope="module")
def chunks():
    sources = [
        ("AAPL_margins", "Apple lowered its gross margin guidance for the upcoming quarter."),
        ("MSFT_partnership", "Microsoft announced a major cloud-services partnership today."),
        ("NVDA_supply", "Nvidia reported supply-chain delays affecting GPU shipments."),
        ("META_ai", "Meta unveiled a new AI infrastructure initiative."),
    ]
    out = []
    for sid, text in sources:
        out.extend(chunk_text(text, source_id=sid))
    return out


@pytest.mark.slow
def test_hybrid_retriever_returns_relevant(chunks):
    from finops.retrieval.hybrid import HybridRetriever

    r = HybridRetriever.from_chunks(chunks)
    hits = r.search("margin guidance", top_k=2)
    assert len(hits) >= 1
    assert hits[0].chunk.source_id == "AAPL_margins"
    # RRF score should be positive when at least one modality matched
    assert hits[0].score > 0


@pytest.mark.slow
def test_hybrid_empty_query_returns_empty(chunks):
    from finops.retrieval.hybrid import HybridRetriever

    r = HybridRetriever.from_chunks(chunks)
    assert r.search("", top_k=5) == []


@pytest.mark.slow
def test_dense_retriever_ranks_semantically(chunks):
    """Dense should beat BM25 when no keyword overlap exists."""
    from finops.retrieval.dense import DenseRetriever

    r = DenseRetriever.from_chunks(chunks)
    # "supply" never appears literally in MSFT/META/AAPL chunks; only NVDA
    hits = r.search("chip shortages", top_k=2)
    assert any(h.chunk.source_id == "NVDA_supply" for h in hits)
