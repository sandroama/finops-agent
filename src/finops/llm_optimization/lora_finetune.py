"""LoRA fine-tuning for structured financial signal extraction (RQ1).

Two paths through this module:

  1. **CPU smoke** (default in tests + `make smoke-lora`):
        Uses a tiny `sshleifer/tiny-gpt2` model and ~30 synthetic
        ``(passage, schema_json)`` pairs to verify the full LoRA training
        loop runs end-to-end on a laptop in <30s. The resulting checkpoint
        is *not* useful — its purpose is to keep the pipeline from breaking
        between bigger runs.

  2. **GPU run** (`scripts/run_lora_eval.py` with ``FINOPS_BASE_MODEL`` set):
        Plug in a 7B-class base (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct,
        Mistral-7B). Train on a real ``(passage, gold_json)`` corpus drawn
        from FinQA / TAT-DQA + manual labels. Compare to the zero-shot
        baseline from Phase 1.

The protocol is the same in both cases; only the base model and dataset size
change. Pre-registered hypothesis (RQ1, in
[`docs/research_questions.md`](../../docs/research_questions.md)):

    LoRA fine-tuning on a domain corpus lifts structured-extraction F1 by ≥10
    absolute points over zero-shot prompting at the same model size.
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
class LoraTrainingConfig:
    base_model: str = DEFAULT_BASE_MODEL
    output_dir: Path = field(default_factory=lambda: Path("./checkpoints/lora_phase2"))
    rank: int = 8  # ablated in {8, 16, 32} for the RQ1 table
    alpha: int = 16
    dropout: float = 0.05
    learning_rate: float = 2e-4
    num_epochs: int = 1  # CPU smoke; bump to 3 on GPU
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_seq_length: int = 512
    save_strategy: str = "epoch"
    seed: int = 42

    def as_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["output_dir"] = str(self.output_dir)
        return d


@dataclass(frozen=True)
class SyntheticExample:
    """A (passage, gold-extraction-json) pair for the smoke run."""

    passage: str
    gold_json: str


def make_synthetic_dataset(n: int = 30) -> list[SyntheticExample]:
    """Generate a tiny labeled set so the smoke training loop has work to do.

    The pattern is rigid by design: the LoRA adapter only needs to learn that
    the model's output should match the schema, not what the schema means.
    Phase-2-real swaps this for a real corpus.
    """
    templates = [
        (
            "Apple lowered its gross margin guidance for Q{q}.",
            '{{"event_type":"margin_pressure","sentiment":"negative","ticker":"AAPL"}}',
        ),
        (
            "Microsoft raised revenue guidance citing cloud strength.",
            '{{"event_type":"guidance_change","sentiment":"positive","ticker":"MSFT"}}',
        ),
        (
            "Nvidia disclosed supply-chain risk affecting GPU shipments.",
            '{{"event_type":"supply_chain","sentiment":"negative","ticker":"NVDA"}}',
        ),
    ]
    out: list[SyntheticExample] = []
    for i in range(n):
        passage_tmpl, gold = templates[i % len(templates)]
        out.append(
            SyntheticExample(
                passage=passage_tmpl.format(q=(i % 4) + 1),
                gold_json=gold.format(),
            )
        )
    return out


def build_training_prompt(passage: str, gold_json: str) -> str:
    """Concatenate the prompt + gold output for causal-LM training."""
    return f"Passage: {passage}\nExtraction: {gold_json}\n"


def run_lora_training(
    cfg: LoraTrainingConfig | None = None,
    examples: list[SyntheticExample] | None = None,
) -> dict[str, Any]:
    """Run LoRA training end-to-end. Returns a metrics summary dict.

    On CPU with the tiny default base, this completes in <30s and produces an
    adapter checkpoint at ``cfg.output_dir``. Use that to verify the protocol
    before kicking off a real GPU run.

    Args:
        cfg: training config; defaults to ``LoraTrainingConfig()``
        examples: training set; defaults to 30 synthetic examples

    Returns:
        ``{"base_model", "n_examples", "n_epochs", "rank", "final_loss",
           "checkpoint"}``
    """
    cfg = cfg or LoraTrainingConfig()
    examples = examples or make_synthetic_dataset(n=30)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # Lazy imports — keeps the package importable without ML deps installed
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as e:  # pragma: no cover  — extras handle this
        raise ImportError(
            "Heavy ML deps required. `pip install -e .` from the repo root."
        ) from e

    torch.manual_seed(cfg.seed)

    logger.info(f"Loading base model: {cfg.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model)

    lora_cfg = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    raw = [build_training_prompt(e.passage, e.gold_json) for e in examples]
    dataset = Dataset.from_dict({"text": raw})

    def tok(batch):
        return tokenizer(
            batch["text"], truncation=True, max_length=cfg.max_seq_length, padding="max_length"
        )

    tokenized = dataset.map(tok, batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    args = TrainingArguments(
        output_dir=str(cfg.output_dir),
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        save_strategy=cfg.save_strategy,
        logging_strategy="epoch",
        report_to=[],
        seed=cfg.seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=collator,
    )

    logger.info(f"Training {len(examples)} examples × {cfg.num_epochs} epochs (rank={cfg.rank})")
    train_out = trainer.train()
    final_loss = float(train_out.training_loss)
    logger.info(f"Training done. Final loss: {final_loss:.4f}")

    metrics = {
        "base_model": cfg.base_model,
        "n_examples": len(examples),
        "n_epochs": cfg.num_epochs,
        "rank": cfg.rank,
        "final_loss": final_loss,
        "checkpoint": str(cfg.output_dir),
    }
    (cfg.output_dir / "training_summary.json").write_text(json.dumps(metrics, indent=2))
    return metrics
