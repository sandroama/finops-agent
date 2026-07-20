"""Dense retrieval baseline.

Phase 1 dense retriever using sentence-transformers + an in-memory NumPy
index. Defers the model load until first encode (so import stays cheap and
tests don't have to download weights).

For Phase 2+ we swap the in-memory store for Qdrant; the `Retriever` interface
stays the same so the rest of the project doesn't care.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from finops.ingestion.chunker import Chunk

DEFAULT_MODEL = os.getenv("FINOPS_EMBED_MODEL", "BAAI/bge-small-en-v1.5")


@dataclass
class DenseHit:
    chunk: Chunk
    score: float


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return x / norms


class DenseRetriever:
    """Sentence-transformer-backed dense retriever.

    Heavy ML imports happen on first call to ``encode``; building the
    retriever is cheap.
    """

    def __init__(self, chunks: Sequence[Chunk], model_name: str = DEFAULT_MODEL):
        if not chunks:
            raise ValueError("DenseRetriever requires a non-empty chunk list.")
        self._chunks = list(chunks)
        self._model_name = model_name
        self._model = None
        self._embeddings: np.ndarray | None = None

    @classmethod
    def from_chunks(
        cls, chunks: Sequence[Chunk], model_name: str = DEFAULT_MODEL
    ) -> DenseRetriever:
        retriever = cls(chunks, model_name=model_name)
        retriever._ensure_index()
        return retriever

    def _ensure_model(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover  — extras handle this
            raise ImportError(
                "sentence-transformers is required. `pip install -e .` from the repo root."
            ) from e
        self._model = SentenceTransformer(self._model_name)

    def _ensure_index(self) -> None:
        if self._embeddings is not None:
            return
        self._ensure_model()
        embs = self._model.encode(
            [c.text for c in self._chunks],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        self._embeddings = embs.astype(np.float32, copy=False)

    def encode_query(self, query: str) -> np.ndarray:
        self._ensure_model()
        emb = self._model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return _l2_normalize(emb.astype(np.float32, copy=False))[0]

    def search(self, query: str, top_k: int = 5) -> list[DenseHit]:
        if not query.strip():
            return []
        self._ensure_index()
        q = self.encode_query(query)
        # Both q and self._embeddings are L2-normalized → dot = cosine.
        sims = self._embeddings @ q
        top_k = min(top_k, len(self._chunks))
        # argpartition for speed on large indexes
        if top_k <= 0:
            return []
        idxs = np.argpartition(-sims, top_k - 1)[:top_k]
        idxs = idxs[np.argsort(-sims[idxs])]
        return [DenseHit(self._chunks[int(i)], float(sims[int(i)])) for i in idxs]

    def __len__(self) -> int:
        return len(self._chunks)
