"""Cross-encoder reranker.

Phase 1: a thin wrapper around sentence-transformers' CrossEncoder for
``BAAI/bge-reranker-base`` (or any cross-encoder you point it at).

The reranker runs *after* the candidate retrievers (BM25 / dense / hybrid)
and re-orders the top-N candidates by joint (query, document) relevance —
typically lifting answer accuracy by 2-4 pts at modest latency cost.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

from finops.ingestion.chunker import Chunk

DEFAULT_MODEL = os.getenv("FINOPS_RERANKER_MODEL", "BAAI/bge-reranker-base")


@dataclass
class RerankedHit:
    chunk: Chunk
    score: float  # cross-encoder relevance score (model-specific scale)
    prior_rank: int  # 1-indexed rank from the retriever before reranking


class CrossEncoderReranker:
    """Lazy-loading wrapper around sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self._model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:  # pragma: no cover
            raise ImportError("sentence-transformers required for the reranker.") from e
        self._model = CrossEncoder(self._model_name)

    def rerank(
        self,
        query: str,
        candidates: Sequence[Chunk],
        *,
        top_k: int | None = None,
    ) -> list[RerankedHit]:
        if not candidates:
            return []
        self._ensure_loaded()

        pairs = [(query, c.text) for c in candidates]
        scores = self._model.predict(pairs).tolist()
        ranked = sorted(
            range(len(candidates)),
            key=lambda i: -scores[i],
        )
        out = [
            RerankedHit(
                chunk=candidates[i],
                score=float(scores[i]),
                prior_rank=i + 1,  # by input order
            )
            for i in ranked
        ]
        return out[:top_k] if top_k else out
