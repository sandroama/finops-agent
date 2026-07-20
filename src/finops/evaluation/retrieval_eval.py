"""Retrieval evaluation metrics — recall@k, MRR, hit@k.

Compatible with any retriever that exposes ``.search(query, top_k) -> list``
where each result has a ``.chunk.chunk_id`` (BM25 / dense / hybrid). The
reranker is treated as a post-processor whose hits also expose
``.chunk.chunk_id``, so the same eval works downstream.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RetrievalExample:
    query: str
    relevant_chunk_ids: frozenset[str]


@dataclass
class RetrievalMetrics:
    n_examples: int  # scoreable examples (non-empty gold set) — the CI denominator
    recall_at_k: float  # share of relevant chunks recovered in top-k (averaged)
    mrr: float  # mean reciprocal rank of the first relevant chunk
    hit_at_k: float  # share of queries with ≥1 relevant chunk in top-k

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_examples": self.n_examples,
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr": round(self.mrr, 4),
            "hit_at_k": round(self.hit_at_k, 4),
        }


class _SearchHit(Protocol):
    @property
    def chunk(self) -> _HasChunkId: ...


class _HasChunkId(Protocol):
    @property
    def chunk_id(self) -> str: ...


def evaluate_retriever(
    retriever,
    examples: Iterable[RetrievalExample],
    *,
    top_k: int = 5,
) -> RetrievalMetrics:
    """Score a retriever across a list of (query, relevant_ids) examples.

    Args:
        retriever: anything with ``.search(query, top_k) -> list[hit]``
                    where ``hit.chunk.chunk_id`` is a string.
        examples: queries + their gold-relevant chunk ids
        top_k: cutoff for recall@k / hit@k

    Returns:
        ``RetrievalMetrics``.
    """
    # Examples with an empty gold set are unscoreable and are excluded from
    # every denominator (previously they were skipped from the numerators but
    # still counted in n, silently deflating recall/MRR/hit@k).
    examples = [ex for ex in examples if ex.relevant_chunk_ids]
    n = len(examples)
    if n == 0:
        return RetrievalMetrics(0, 0.0, 0.0, 0.0)

    recall_sum = 0.0
    rr_sum = 0.0
    hit_count = 0

    for ex in examples:
        hits = retriever.search(ex.query, top_k=top_k)
        retrieved_ids = [h.chunk.chunk_id for h in hits]
        relevant = set(ex.relevant_chunk_ids)
        retrieved_set = set(retrieved_ids)

        recall_sum += len(retrieved_set & relevant) / len(relevant)
        # First relevant rank for MRR
        first_relevant_rank: int | None = None
        for rank, rid in enumerate(retrieved_ids, start=1):
            if rid in relevant:
                first_relevant_rank = rank
                break
        if first_relevant_rank is not None:
            rr_sum += 1.0 / first_relevant_rank
            hit_count += 1

    return RetrievalMetrics(
        n_examples=n,
        recall_at_k=recall_sum / n,
        mrr=rr_sum / n,
        hit_at_k=hit_count / n,
    )


def summary_table(metrics: RetrievalMetrics) -> str:
    rows = [
        ("Examples", metrics.n_examples),
        ("Recall@k", f"{metrics.recall_at_k:.3f}"),
        ("MRR", f"{metrics.mrr:.3f}"),
        ("Hit@k", f"{metrics.hit_at_k:.3f}"),
    ]
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"  {k.ljust(width)} : {v}" for k, v in rows)
