"""Doc/artifact consistency regression tests.

These lock the *documented headline numbers* to the committed results JSON in
``docs/results/`` so a future doc edit can't silently drift from the source of
truth. This directly guards against the class of bug that previously appeared
in ``phase4.md`` (a decimal-MB value mislabeled as MiB while the JSON byte
counts were correct).

Pure offline JSON reads — no model download, no FAISS, no torch. Fast suite.
The asserted constants are read straight from the artifacts; this test does
not invent or recompute any benchmark, it only checks the published numbers
still match the files they cite.
"""

import json
from pathlib import Path

# ``tests/`` lives directly under the project root.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_RESULTS = _PROJECT_ROOT / "docs" / "results"


def _load(name: str):
    path = _RESULTS / name
    assert path.exists(), f"missing committed results artifact: {path}"
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# RQ3 — torch dynamic int8 (phase 4): the 47.5% memory-cut headline
# --------------------------------------------------------------------------- #


def test_phase4_byte_counts_match_committed_json():
    """fp32 / int8 model byte counts are the exact values the docs cite."""
    rows = {r["config"]: r for r in _load("phase4_torch_quant.json")}
    assert rows["fp32"]["model_bytes"] == 90_861_056
    assert rows["int8_dynamic"]["model_bytes"] == 47_719_424


def test_phase4_memory_reduction_rounds_to_475_percent():
    """1 - int8/fp32 must round to 0.475 — the README/phase4.md headline."""
    rows = {r["config"]: r for r in _load("phase4_torch_quant.json")}
    fp32 = rows["fp32"]["model_bytes"]
    int8 = rows["int8_dynamic"]["model_bytes"]
    reduction = 1 - (int8 / fp32)
    assert round(reduction, 3) == 0.475


def test_phase4_overlap_rounds_to_0989():
    """The hidden-state fingerprint overlap is the documented 0.989."""
    rows = {r["config"]: r for r in _load("phase4_torch_quant.json")}
    assert round(rows["int8_dynamic"]["output_token_overlap"], 3) == 0.989
    assert rows["fp32"]["output_token_overlap"] == 1.0


# --------------------------------------------------------------------------- #
# RQ4 — FAISS vector quant (phase 5): the 192× + recall-parity headline
# --------------------------------------------------------------------------- #


def test_phase5_192x_compression_ratio():
    """1,536 (flat fp32) / 8 (IVF-PQ m=8) bytes-per-vec is exactly 192×."""
    rows = {r["config"]: r for r in _load("phase5_vector_quant.json")}
    flat = rows["flat_fp32"]["bytes_per_vector"]
    pq8 = rows["ivfpq_m8"]["bytes_per_vector"]
    assert flat == 1536
    assert pq8 == 8
    assert flat / pq8 == 192


def test_phase5_recall_parity_across_all_variants():
    """All FAISS variants tie on recall@10 = 0.375 and recall@5 = 0.25.

    The defensible RQ4 claim is *parity*, so every committed variant must
    carry the identical per-query recall (the exact equality the docs cite).
    """
    data = _load("phase5_vector_quant.json")
    assert len(data) == 5
    recall10 = {r["recall_at_10"] for r in data}
    recall5 = {r["recall_at_5"] for r in data}
    assert recall10 == {0.375}
    assert recall5 == {0.25}


def test_phase5_query_set_size_is_n16():
    """The recall CI is built on n = 16 queries — guard that sample size."""
    data = _load("phase5_vector_quant.json")
    assert {r["n_queries"] for r in data} == {16}
    assert {r["n_docs"] for r in data} == {320}
