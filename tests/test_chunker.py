"""Tests for the chunker — deterministic, no network."""

from finops.ingestion.chunker import chunk_text


def test_chunk_short_text_one_chunk():
    text = "Short paragraph that fits in a single chunk."
    chunks = chunk_text(text, source_id="t", chunk_size_tokens=800)
    assert len(chunks) == 1
    assert chunks[0].text == text
    assert chunks[0].chunk_id == "t::chunk_00000"


def test_chunk_long_text_multiple_chunks():
    paras = [f"Paragraph number {i} containing several words." * 30 for i in range(20)]
    text = "\n\n".join(paras)
    chunks = chunk_text(text, source_id="t", chunk_size_tokens=200, chunk_overlap_tokens=20)
    assert len(chunks) > 1
    # chunk ids monotonic
    for i, c in enumerate(chunks):
        assert c.chunk_id == f"t::chunk_{i:05d}"


def test_chunk_empty_returns_empty():
    assert chunk_text("", source_id="t") == []
    assert chunk_text("   \n  \n  ", source_id="t") == []


def test_chunk_preserves_source_id():
    chunks = chunk_text("hello world", source_id="AAPL_10K_2024")
    assert chunks[0].source_id == "AAPL_10K_2024"
