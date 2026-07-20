"""Tests for the confidence-interval reporter (scripts/compute_cis.py).

These verify the *statistical* claims the EVALUATION_REPORT makes:
  - the recall@10 Wilson CI recovered from the committed aggregate,
  - that no CI is fabricated when per-sample data is absent,
  - that the bootstrap path activates (and is correct) when a real per-sample
    array is present.

All fixtures here are tiny, clearly-labeled synthetic JSON written to
``tmp_path`` — never committed, never presented as a measured result.
"""

import importlib.util
import json
from pathlib import Path

import pytest

# scripts/ is not an importable package; load the module by path.
_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "compute_cis.py"
_spec = importlib.util.spec_from_file_location("compute_cis", _SCRIPT)
cci = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(cci)


def test_wilson_interval_matches_known_value():
    """6/16 successes → Wilson 95% CI ≈ [0.185, 0.614] (the recall@10 headline)."""
    low, high = cci.wilson_interval(6, 16)
    assert low == pytest.approx(0.1848, abs=1e-3)
    assert high == pytest.approx(0.6136, abs=1e-3)
    # Interval must bracket the point estimate.
    assert low < 6 / 16 < high


def test_wilson_interval_edge_cases():
    assert cci.wilson_interval(0, 0) == (0.0, 0.0)
    lo0, hi0 = cci.wilson_interval(0, 16)
    assert lo0 == 0.0 and 0.0 < hi0 < 1.0  # no successes -> lower bound pinned at 0
    lon, hin = cci.wilson_interval(16, 16)
    assert hin == 1.0 and 0.0 < lon < 1.0  # all successes -> upper bound pinned at 1


def test_clopper_pearson_brackets_wilson_point():
    """Exact interval should also bracket the proportion and be wider-or-equal at the tails."""
    wlo, whi = cci.wilson_interval(6, 16)
    clo, chi = cci.clopper_pearson_interval(6, 16)
    assert clo < 6 / 16 < chi
    # Clopper–Pearson is conservative: its band contains the Wilson point ends.
    assert clo <= wlo + 1e-6
    assert chi >= whi - 1e-6


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    sample = [1.0] * 6 + [0.0] * 10  # mean 0.375, like 6/16 recall
    a = cci.bootstrap_ci(sample, "mean", iters=2000, seed=0)
    b = cci.bootstrap_ci(sample, "mean", iters=2000, seed=0)
    assert a["available"] is True
    assert a["ci_low"] == b["ci_low"] and a["ci_high"] == b["ci_high"]  # seeded → reproducible
    assert a["point"] == pytest.approx(0.375)
    assert a["ci_low"] <= 0.375 <= a["ci_high"]
    assert a["n"] == 16


def test_bootstrap_ci_empty_sample_is_unavailable():
    out = cci.bootstrap_ci([], "mean")
    assert out["available"] is False


def test_phase5_reports_binomial_ci_but_no_bootstrap_without_per_sample(tmp_path: Path):
    """Committed-style aggregate (no per-query array) → Wilson CI present, bootstrap absent."""
    (tmp_path / "phase5_vector_quant.json").write_text(
        json.dumps(
            [{"config": "ivfpq_m8", "n_queries": 16, "recall_at_10": 0.375, "bytes_per_vector": 8}]
        )
    )
    out = cci.analyze_phase5(tmp_path)
    assert len(out) == 1
    e = out[0]
    assert e["successes"] == 6 and e["n_queries"] == 16
    assert "wilson_95" in e and "clopper_pearson_95" in e
    assert "bootstrap_mean_95" not in e  # no fabricated resampling


def test_phase5_bootstrap_activates_with_real_per_query_array(tmp_path: Path):
    per_q = [1] * 6 + [0] * 10
    (tmp_path / "phase5_vector_quant.json").write_text(
        json.dumps(
            [
                {
                    "config": "ivfpq_m8",
                    "n_queries": 16,
                    "recall_at_10": 0.375,
                    "per_query_recall_at_10": per_q,
                    "bytes_per_vector": 8,
                }
            ]
        )
    )
    e = cci.analyze_phase5(tmp_path)[0]
    assert e["bootstrap_mean_95"]["available"] is True
    assert e["bootstrap_mean_95"]["point"] == pytest.approx(0.375)


def test_phase4_memory_reduction_is_exact_and_overlap_has_no_ci(tmp_path: Path):
    (tmp_path / "phase4_torch_quant.json").write_text(
        json.dumps(
            [
                {
                    "config": "fp32",
                    "n_calls": 8,
                    "output_token_overlap": 1.0,
                    "model_bytes": 90861056,
                },
                {
                    "config": "int8_dynamic",
                    "n_calls": 8,
                    "output_token_overlap": 0.989,
                    "model_bytes": 47719424,
                },
            ]
        )
    )
    out = cci.analyze_phase4(tmp_path)
    mem = next(e for e in out if e["metric"] == "memory_reduction")
    assert mem["exact"] is True
    assert mem["point"] == pytest.approx(0.4748, abs=1e-3)  # the 47.5% headline
    overlaps = [e for e in out if e["metric"] == "output_token_overlap"]
    assert overlaps and all("bootstrap_mean_95" not in e for e in overlaps)  # n=1 scalar → no CI


def test_missing_results_dir_yields_empty_not_crash(tmp_path: Path):
    assert cci.analyze_phase4(tmp_path) == []
    assert cci.analyze_phase5(tmp_path) == []
