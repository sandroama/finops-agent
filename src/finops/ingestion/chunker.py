"""Token-bounded text chunker.

Phase 1 task: produce overlapping chunks suitable for retrieval indexing.

We use a simple character-based proxy for tokens (1 token ≈ 4 chars for English
financial text — close enough for chunk-size budgeting). Swap in a tiktoken-based
counter for production accuracy; the interface stays the same.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """A single retrievable chunk."""

    chunk_id: str
    source_id: str
    text: str
    char_start: int
    char_end: int


def _approx_tokens(text: str) -> int:
    """Cheap token-count proxy for budgeting. ~4 chars per English token."""
    return max(1, len(text) // 4)


def chunk_text(
    text: str,
    source_id: str,
    chunk_size_tokens: int = 800,
    chunk_overlap_tokens: int = 100,
) -> list[Chunk]:
    """Chunk a single document into overlapping pieces.

    Strategy: split by paragraphs (double newline), greedily pack paragraphs
    into chunks until the next paragraph would exceed the token budget. Then
    back up by `overlap_tokens` worth of text for the next chunk.

    Args:
        text: full document text
        source_id: identifier (e.g. "AAPL_10K_2024_Q4")
        chunk_size_tokens: target chunk size
        chunk_overlap_tokens: overlap between consecutive chunks

    Returns:
        List of Chunks with stable, deterministic chunk_ids.
    """
    if not text.strip():
        return []

    # Cheap paragraph split — works well for SEC filings + transcripts
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks: list[Chunk] = []
    cursor = 0  # char offset in original text
    buf: list[str] = []
    buf_start = 0
    buf_tokens = 0

    def flush(end: int) -> None:
        nonlocal buf, buf_tokens, buf_start
        if not buf:
            return
        chunk_text_ = "\n\n".join(buf).strip()
        if chunk_text_:
            chunks.append(
                Chunk(
                    chunk_id=f"{source_id}::chunk_{len(chunks):05d}",
                    source_id=source_id,
                    text=chunk_text_,
                    char_start=buf_start,
                    char_end=end,
                )
            )
        buf = []
        buf_tokens = 0

    for para in paragraphs:
        p_tokens = _approx_tokens(para)
        para_start = text.find(para, cursor)
        if para_start < 0:
            para_start = cursor
        para_end = para_start + len(para)

        if buf_tokens + p_tokens > chunk_size_tokens and buf:
            flush(para_start)
            # Start next buf with overlap from the tail of the just-flushed chunk
            if chunks and chunk_overlap_tokens > 0:
                tail = chunks[-1].text[-(chunk_overlap_tokens * 4) :]
                buf = [tail]
                buf_tokens = _approx_tokens(tail)
                buf_start = chunks[-1].char_end - len(tail)
            else:
                buf_start = para_start

        if not buf:
            buf_start = para_start
        buf.append(para)
        buf_tokens += p_tokens
        cursor = para_end

    flush(cursor)
    return chunks


def chunk_documents(docs: Iterable[tuple[str, str]], **kwargs: int) -> list[Chunk]:
    """Chunk multiple (source_id, text) documents.

    Args:
        docs: iterable of (source_id, text) tuples
        **kwargs: forwarded to chunk_text

    Returns:
        Flat list of Chunks across all documents.
    """
    out: list[Chunk] = []
    for source_id, text in docs:
        out.extend(chunk_text(text, source_id, **kwargs))
    return out
