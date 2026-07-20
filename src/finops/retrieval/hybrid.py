"""Hybrid retrieval — Reciprocal Rank Fusion of BM25 + dense.

RRF is the practical sweet spot for combining lexical and semantic retrieval:
it's score-free, hyperparameter-light (just ``k``), and consistently beats
either modality alone on noisy domains like SEC filings.

Reference: Cormack et al., 2009 — *"Reciprocal Rank Fusion outperforms
Condorcet and individual rank learning methods."*
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from finops.ingestion.chunker import Chunk
from finops.retrieval.bm25_baseline import BM25Retriever
from finops.retrieval.dense import DenseRetriever


@dataclass
class HybridHit:
    chunk: Chunk
    score: float  # fused RRF score (higher = better)
    bm25_rank: int | None  # 1-indexed; None if not in BM25 top-N
    dense_rank: int | None


class HybridRetriever:
    """BM25 + dense fused via Reciprocal Rank Fusion.

    Args:
        chunks: corpus
        rrf_k: RRF dampening constant. 60 is the original paper default.
        per_modality_top: how many results each modality returns before fusion.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        rrf_k: int = 60,
        per_modality_top: int = 50,
        dense_retriever: DenseRetriever | None = None,
    ):
        if not chunks:
            raise ValueError("HybridRetriever requires a non-empty chunk list.")
        self._chunks = list(chunks)
        self._rrf_k = rrf_k
        self._per_modality_top = per_modality_top
        self._bm25 = BM25Retriever.from_chunks(self._chunks)
        self._dense = dense_retriever or DenseRetriever.from_chunks(self._chunks)

    @classmethod
    def from_chunks(
        cls,
        chunks: Sequence[Chunk],
        *,
        rrf_k: int = 60,
        per_modality_top: int = 50,
    ) -> HybridRetriever:
        return cls(chunks, rrf_k=rrf_k, per_modality_top=per_modality_top)

    def search(self, query: str, top_k: int = 5) -> list[HybridHit]:
        if not query.strip():
            return []

        bm25_hits = self._bm25.search(query, top_k=self._per_modality_top)
        dense_hits = self._dense.search(query, top_k=self._per_modality_top)

        bm25_rank: dict[str, int] = {h.chunk.chunk_id: i + 1 for i, h in enumerate(bm25_hits)}
        dense_rank: dict[str, int] = {h.chunk.chunk_id: i + 1 for i, h in enumerate(dense_hits)}
        candidate_ids: set[str] = set(bm25_rank) | set(dense_rank)
        chunk_by_id = {c.chunk_id: c for c in self._chunks}

        fused: list[HybridHit] = []
        for cid in candidate_ids:
            score = 0.0
            br = bm25_rank.get(cid)
            dr = dense_rank.get(cid)
            if br is not None:
                score += 1.0 / (self._rrf_k + br)
            if dr is not None:
                score += 1.0 / (self._rrf_k + dr)
            fused.append(
                HybridHit(
                    chunk=chunk_by_id[cid],
                    score=score,
                    bm25_rank=br,
                    dense_rank=dr,
                )
            )

        fused.sort(key=lambda h: -h.score)
        return fused[:top_k]

    @property
    def bm25(self) -> BM25Retriever:
        return self._bm25

    @property
    def dense(self) -> DenseRetriever:
        return self._dense
