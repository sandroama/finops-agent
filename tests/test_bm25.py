"""BM25 baseline tests — deterministic, no network."""

import pytest

from finops.ingestion.chunker import chunk_text
from finops.retrieval.bm25_baseline import BM25Retriever, tokenize


def test_tokenize_basic():
    assert tokenize("Hello, World!") == ["hello", "world"]
    assert tokenize("AAPL — gross margin lowered.") == ["aapl", "gross", "margin", "lowered"]


def test_bm25_retrieves_relevant_chunk_first():
    chunks = []
    chunks.extend(
        chunk_text(
            "Apple lowered its gross margin guidance for the quarter.",
            source_id="AAPL_margins",
        )
    )
    chunks.extend(
        chunk_text(
            "Microsoft announced a major cloud-services partnership today.",
            source_id="MSFT_partnership",
        )
    )
    chunks.extend(
        chunk_text(
            "Nvidia reported supply-chain delays affecting GPU shipments.",
            source_id="NVDA_supply",
        )
    )

    retriever = BM25Retriever.from_chunks(chunks)
    hits = retriever.search("margin guidance lowered", top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.source_id == "AAPL_margins"


def test_bm25_empty_query_returns_no_hits():
    chunks = chunk_text("Anything here.", source_id="t")
    retriever = BM25Retriever.from_chunks(chunks)
    assert retriever.search("", top_k=5) == []
    assert retriever.search("???   ###", top_k=5) == []


def test_bm25_rejects_empty_corpus():
    with pytest.raises(ValueError):
        BM25Retriever.from_chunks([])
