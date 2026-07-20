"""Tests for the Phase-3 DPO module.

Fast tests cover the synthetic-data + config shape; the slow test runs a
full DPO training loop on tiny-gpt2 (~30s on CPU).
"""

import json

import pytest

from finops.llm_optimization.dpo_citation_alignment import (
    DPOTrainingConfig,
    PreferenceExample,
    make_synthetic_preference_set,
)


def test_synthetic_pref_set_shape():
    pairs = make_synthetic_preference_set(n=12)
    assert len(pairs) == 12
    for p in pairs:
        assert isinstance(p, PreferenceExample)
        assert p.prompt and p.chosen and p.rejected
        assert p.chosen != p.rejected


def test_dpo_config_serializes():
    cfg = DPOTrainingConfig(num_epochs=3, beta=0.2)
    d = cfg.as_dict()
    assert d["num_epochs"] == 3
    assert d["beta"] == 0.2
    assert isinstance(d["output_dir"], str)


@pytest.mark.slow
def test_dpo_smoke_training_runs(tmp_path):
    """End-to-end DPO smoke on tiny-gpt2 with 6 preference pairs."""
    from finops.llm_optimization.dpo_citation_alignment import run_dpo_training

    cfg = DPOTrainingConfig(
        output_dir=tmp_path / "dpo_out",
        num_epochs=1,
        max_length=64,
        max_prompt_length=32,
    )
    summary = run_dpo_training(cfg, examples=make_synthetic_preference_set(n=6))
    assert summary["n_examples"] == 6
    assert summary["final_loss"] >= 0  # some non-negative loss reported
    assert (cfg.output_dir / "dpo_summary.json").exists()
    blob = json.loads((cfg.output_dir / "dpo_summary.json").read_text())
    assert blob["base_model"]
