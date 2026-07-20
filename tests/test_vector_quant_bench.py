"""Unit tests for the Phase-5 (RQ4) vector-index benchmark code paths.

Covers the *measured headline*: the 192× compression at recall parity. These
exercise the pure helpers (corpus expansion, bytes/vec accounting, recall@k)
plus one tiny real FAISS index built from a deterministic synthetic embedding
(no model download). The model-loading path stays under ``-m slow`` elsewhere.

The 3-vector embedding fixture here is synthetic and labeled as such — it is a
unit-test scaffold for the recall arithmetic, not a benchmark result.
"""

import numpy as np
import pytest

from finops.llm_optimization import vector_quantization_bench as vqb


def test_expand_corpus_preserves_gold_prefix_and_size():
    """Gold docs must stay at the front so query gold-indexes remain valid."""
    base, _ = vqb._build_corpus_and_queries()
    expanded = vqb._expand_corpus(base, target_size=320)
    assert len(expanded) == 320
    # First len(base) entries are the originals verbatim (suffix "" comes first).
    assert expanded[: len(base)] == base


def test_build_corpus_queries_are_well_formed():
    corpus, queries = vqb._build_corpus_and_queries()
    assert len(corpus) == 16
    assert len(queries) == 16
    for _text, gold in queries:
        assert len(gold) == 1  # exactly one gold doc-id per query
        assert 0 <= gold[0] < len(corpus)  # gold index is in range


def test_bytes_per_vec_matches_documented_compression():
    """1,536 → 8 bytes/vec is the 192× headline; verify each variant's size."""
    dim = 384
    assert vqb._bytes_per_vec("flat_fp32", dim) == dim * 4  # 1536
    assert vqb._bytes_per_vec("scalar_int8", dim) == dim  # 384  (4×)
    assert vqb._bytes_per_vec("ivfpq_m8", dim) == 8  # 192×
    assert vqb._bytes_per_vec("ivfpq_m16", dim) == 16
    assert vqb._bytes_per_vec("ivfpq_m32", dim) == 32
    # The headline ratio.
    assert vqb._bytes_per_vec("flat_fp32", dim) / vqb._bytes_per_vec("ivfpq_m8", dim) == 192


def test_measure_recall_on_tiny_flat_index_is_perfect():
    """A flat exact index over 3 orthogonal vectors must return recall=1.0, mrr=1.0."""
    faiss = pytest.importorskip("faiss")
    embs = np.eye(3, dtype=np.float32)  # 3 orthonormal docs
    index = faiss.IndexFlatIP(3)
    index.add(embs)
    gold = [[0], [1], [2]]
    r5, r10, mrr, p50 = vqb._measure_recall(index, embs, gold, top_k=3)
    assert r5 == pytest.approx(1.0)
    assert r10 == pytest.approx(1.0)
    assert mrr == pytest.approx(1.0)  # each gold doc is the top hit
    assert p50 >= 0.0


def test_measure_recall_counts_misses():
    """If the gold id is never retrievable, recall and mrr are 0."""
    faiss = pytest.importorskip("faiss")
    embs = np.eye(3, dtype=np.float32)
    index = faiss.IndexFlatIP(3)
    index.add(embs)
    # Gold ids point at indexes that the query vectors don't match best.
    gold = [[1], [2], [0]]  # query i best-matches doc i, gold says otherwise
    r5, r10, mrr, _ = vqb._measure_recall(index, embs, gold, top_k=1)
    assert r5 == pytest.approx(0.0)
    assert mrr == pytest.approx(0.0)
