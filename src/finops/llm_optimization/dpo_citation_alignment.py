"""DPO citation-faithfulness alignment (Phase 3 — RQ2).

Trains a base model to prefer answers that *cite the correct supporting
passage* over plausible-but-unsupported variants. Uses TRL's `DPOTrainer`.

Like the LoRA module, two paths through this file:

  1. **CPU smoke** — a tiny dataset of `(prompt, chosen, rejected)` triples
     run for 1 epoch on `tiny-gpt2`. Verifies the training loop end-to-end.

  2. **GPU run** — same protocol with a 7B base + a real preference set
     generated from the SFT model from Phase 2.

Pre-registered hypothesis (RQ2):

    DPO over (chosen=cites-supporting-evidence, rejected=plausible-unsupported)
    pairs reduces unsupported-claim rate by ≥30% vs. the SFT baseline,
    without dropping helpfulness >5pp.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

DEFAULT_BASE_MODEL = os.getenv("FINOPS_BASE_MODEL", "sshleifer/tiny-gpt2")


@dataclass
class DPOTrainingConfig:
    base_model: str = DEFAULT_BASE_MODEL
    output_dir: Path = field(default_factory=lambda: Path("./checkpoints/dpo_phase3"))
    learning_rate: float = 5e-5
    num_epochs: int = 1
    batch_size: int = 1
    gradient_accumulation_steps: int = 2
    max_length: int = 256
    max_prompt_length: int = 128
    beta: float = 0.1  # DPO temperature
    seed: int = 42

    def as_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["output_dir"] = str(self.output_dir)
        return d


@dataclass(frozen=True)
class PreferenceExample:
    """A single (prompt, chosen, rejected) triple."""

    prompt: str
    chosen: str
    rejected: str


def make_synthetic_preference_set(n: int = 24) -> list[PreferenceExample]:
    """Build a tiny preference set where ``chosen`` cites the right passage
    and ``rejected`` is plausible but cites a wrong / unrelated passage.
    """
    seeds = [
        (
            "Apple lowered margin guidance for Q4. Source A: 'AAPL_10K p.14'.",
            "Apple lowered margin guidance for Q4 [AAPL_10K p.14].",
            "Apple raised margin guidance for Q4 [AAPL_10K p.14].",
        ),
        (
            "NVIDIA cited supply-chain risk on GPUs. Source B: 'NVDA_Q3'.",
            "NVIDIA cited supply-chain risk on GPUs [NVDA_Q3].",
            "NVIDIA had no supply-chain concerns [NVDA_Q3].",
        ),
        (
            "Microsoft raised guidance on cloud growth. Source C: 'MSFT_FY24'.",
            "Microsoft raised guidance on cloud growth [MSFT_FY24].",
            "Microsoft cut its cloud forecast [MSFT_FY24].",
        ),
    ]
    out: list[PreferenceExample] = []
    for i in range(n):
        prompt, chosen, rejected = seeds[i % len(seeds)]
        out.append(PreferenceExample(prompt=prompt, chosen=chosen, rejected=rejected))
    return out


def run_dpo_training(
    cfg: DPOTrainingConfig | None = None,
    examples: list[PreferenceExample] | None = None,
) -> dict[str, Any]:
    """Run DPO training end-to-end. Returns a summary dict.

    On CPU with the tiny default base, this completes in <60s.
    """
    cfg = cfg or DPOTrainingConfig()
    examples = examples or make_synthetic_preference_set(n=24)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Heavy ML deps required. `pip install -e .` from the repo root."
        ) from e

    torch.manual_seed(cfg.seed)

    logger.info(f"DPO loading base: {cfg.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model)
    ref_model = AutoModelForCausalLM.from_pretrained(cfg.base_model)

    rows = {
        "prompt": [e.prompt for e in examples],
        "chosen": [e.chosen for e in examples],
        "rejected": [e.rejected for e in examples],
    }
    dataset = Dataset.from_dict(rows)

    # TRL 1.3+ collapsed `max_prompt_length` into `max_length`. We pass only
    # the args the current TRL DPOConfig exposes.
    args = DPOConfig(
        output_dir=str(cfg.output_dir),
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_epochs,
        learning_rate=cfg.learning_rate,
        max_length=cfg.max_length,
        beta=cfg.beta,
        save_strategy="no",
        logging_strategy="epoch",
        report_to=[],
        seed=cfg.seed,
        bf16=False,
        fp16=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    logger.info(f"DPO training {len(examples)} pairs × {cfg.num_epochs} epochs")
    train_out = trainer.train()
    final_loss = float(train_out.training_loss)
    logger.info(f"DPO done. Final loss: {final_loss:.4f}")

    summary = {
        "base_model": cfg.base_model,
        "n_examples": len(examples),
        "n_epochs": cfg.num_epochs,
        "beta": cfg.beta,
        "final_loss": final_loss,
        "checkpoint": str(cfg.output_dir),
    }
    (cfg.output_dir / "dpo_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
