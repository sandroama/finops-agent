"""Smoke tests for the Phase-2 LoRA module.

The training-loop smoke runs `sshleifer/tiny-gpt2` for 1 epoch on 30 synthetic
examples — completes in <30s on CPU and downloads ~5 MB of weights once.
Marked `slow` so the default fast suite stays clean.
"""

import json
from pathlib import Path

import pytest

from finops.llm_optimization.lora_finetune import (
    LoraTrainingConfig,
    SyntheticExample,
    build_training_prompt,
    make_synthetic_dataset,
)


def test_synthetic_dataset_shape():
    ds = make_synthetic_dataset(n=12)
    assert len(ds) == 12
    for ex in ds:
        assert isinstance(ex, SyntheticExample)
        assert "Apple" in ex.passage or "Microsoft" in ex.passage or "Nvidia" in ex.passage
        # Each gold is valid JSON
        json.loads(ex.gold_json)


def test_build_training_prompt_includes_both_segments():
    prompt = build_training_prompt("Apple lowered guidance.", '{"event":"x"}')
    assert "Passage:" in prompt
    assert "Extraction:" in prompt
    assert "Apple lowered guidance." in prompt


def test_lora_config_serializes():
    cfg = LoraTrainingConfig(rank=16)
    d = cfg.as_dict()
    assert d["rank"] == 16
    assert isinstance(d["output_dir"], str)


@pytest.mark.slow
def test_lora_smoke_training_runs(tmp_path: Path):
    """End-to-end smoke: tiny-gpt2 + 30 examples + 1 epoch on CPU."""
    from finops.llm_optimization.lora_finetune import run_lora_training

    cfg = LoraTrainingConfig(
        output_dir=tmp_path / "lora_out",
        rank=4,
        num_epochs=1,
        gradient_accumulation_steps=2,
        max_seq_length=64,
    )
    metrics = run_lora_training(cfg, examples=make_synthetic_dataset(n=8))
    assert metrics["n_examples"] == 8
    assert metrics["rank"] == 4
    assert metrics["final_loss"] > 0
    assert (cfg.output_dir / "training_summary.json").exists()
