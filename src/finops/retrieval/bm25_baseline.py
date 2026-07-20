"""BM25 retrieval baseline.

The honest baseline that every Phase-1 RAG system needs. Dense retrieval
must beat this *with statistical significance* to justify its complexity
on small / lexical-overlap-heavy domains like SEC filings.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from finops.ingestion.chunker import Chunk

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


def tokenize(text: str) -> list[str]:
    """Lowercase, alphanumeric tokens. Sufficient for BM25 baseline."""
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class RetrievalHit:
    chunk: Chunk
    score: float


class BM25Retriever:
    """Wraps rank-bm25 for our Chunk objects.

    Usage:
        r = BM25Retriever.from_chunks(chunks)
        hits = r.search("revenue guidance", top_k=5)
    """

    def __init__(self, chunks: Sequence[Chunk], bm25: BM25Okapi):
        self._chunks = list(chunks)
        self._bm25 = bm25

    @classmethod
    def from_chunks(cls, chunks: Sequence[Chunk]) -> BM25Retriever:
        if not chunks:
            raise ValueError("Cannot build BM25 over empty chunk list.")
        tokenized = [tokenize(c.text) for c in chunks]
        return cls(chunks, BM25Okapi(tokenized))

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        # Top-k by score, descending. Ties broken by chunk position.
        ranked = sorted(
            range(len(scores)),
            key=lambda i: (-scores[i], i),
        )[:top_k]
        return [RetrievalHit(self._chunks[i], float(scores[i])) for i in ranked]

    def __len__(self) -> int:
        return len(self._chunks)
