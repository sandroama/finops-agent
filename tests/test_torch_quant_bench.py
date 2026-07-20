"""Unit tests for the Phase-4 (RQ3) torch-quant benchmark code paths.

Covers the *measured headline*: the 47.5% memory cut at 0.989 hidden-state
overlap. These exercise the two pure helpers — byte accounting and the
fingerprint cosine — with a tiny hand-built ``nn.Module`` so no model is
downloaded. The MiniLM-loading path stays out of the fast suite.

The toy weights here are a unit-test scaffold for the size/overlap arithmetic,
explicitly not a benchmark result.
"""

import math

import pytest

from finops.llm_optimization import torch_quant_bench as tqb


def test_hidden_state_overlap_identity_is_one():
    v = [0.1, -0.2, 0.3, 0.4]
    assert tqb._hidden_state_overlap(v, v) == pytest.approx(1.0)


def test_hidden_state_overlap_orthogonal_is_zero():
    assert tqb._hidden_state_overlap([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_hidden_state_overlap_matches_manual_cosine():
    a = [1.0, 2.0, 3.0]
    b = [2.0, 1.0, 0.5]
    dot = 1 * 2 + 2 * 1 + 3 * 0.5
    expect = dot / (math.sqrt(14) * math.sqrt(5.25))
    assert tqb._hidden_state_overlap(a, b) == pytest.approx(expect)


def test_hidden_state_overlap_guards_bad_input():
    assert tqb._hidden_state_overlap([], [1.0]) == 0.0  # empty
    assert tqb._hidden_state_overlap([1.0, 2.0], [1.0]) == 0.0  # length mismatch


@pytest.mark.slow
def test_model_size_drops_under_int8_dynamic_quant():
    """The size helper must reflect a real fp32 → int8 Linear-weight reduction.

    This is the mechanism behind the 47.5% headline: quantize_dynamic swaps
    fp32 Linear weights for int8, so the measured byte count must shrink.

    Marked ``slow``: ``quantize_dynamic`` pulls in torch's native quantized
    backend, which on macOS arm64 can conflict with faiss's OpenMP runtime
    when both heavy ops execute in the same interpreter (the fast suite also
    builds a faiss index). Gating it keeps the default ``pytest -m "not slow"``
    run free of that native-library interaction, matching the project's
    convention that model/native-heavy runs live behind ``-m slow``.
    """
    torch = pytest.importorskip("torch")
    from torch.ao.quantization import quantize_dynamic

    if "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"
    elif "fbgemm" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "fbgemm"

    # A Linear-heavy toy model so dynamic quant has weights to convert.
    fp32 = torch.nn.Sequential(
        torch.nn.Linear(256, 256),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 256),
    )
    fp32_bytes = tqb._model_size_on_disk(fp32)
    int8 = quantize_dynamic(fp32, {torch.nn.Linear}, dtype=torch.qint8)
    int8_bytes = tqb._model_size_on_disk(int8)

    assert fp32_bytes > 0
    # int8 weights are ~4× smaller than fp32; the byte count must drop.
    assert int8_bytes < fp32_bytes
