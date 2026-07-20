"""Tests for the quantization-bench harness (CPU-runnable subset)."""

from pathlib import Path

import pytest

from finops.extraction.llm_backend import MockLLMBackend
from finops.llm_optimization.quantization_bench import (
    benchmark_backends,
    benchmark_one,
    benchmark_quant_variants,
    default_examples,
    write_report,
)


def test_default_examples_have_gold_labels():
    examples = default_examples()
    assert len(examples) >= 5
    for ex in examples:
        assert ex.gold.signals
        assert ex.gold.signals[0].ticker is not None


def test_benchmark_one_collects_metrics():
    result = benchmark_one(MockLLMBackend(), default_examples(), label="mock")
    assert result.n_examples >= 5
    assert result.latency_p50_ms >= 0
    assert 0 <= result.json_validity_rate <= 1.0
    assert 0 <= result.event_f1 <= 1.0


def test_benchmark_backends_skips_missing_keys():
    """Without API keys, only `mock` should produce a result."""
    results = benchmark_backends(["mock", "openai", "anthropic"])
    backends = {r.backend for r in results}
    assert "mock" in backends


def test_write_report_emits_md_and_json(tmp_path: Path):
    results = benchmark_backends(["mock"])
    md_path = write_report(results, tmp_path / "bench.json")
    assert md_path.exists()
    assert (tmp_path / "bench.json").exists()
    md = md_path.read_text()
    assert "Backend" in md and "p50" in md


def test_quant_variants_phase4_stub_raises():
    with pytest.raises(NotImplementedError, match="Phase 4"):
        benchmark_quant_variants()
