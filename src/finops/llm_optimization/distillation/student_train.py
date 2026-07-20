"""Phase 6 — student-distillation training loop (RQ5).

Tiny KD smoke that runs on CPU: a `tiny-gpt2` "teacher" produces logits over
synthetic prompts; a `tiny-gpt2`-derivative "student" is trained to match
those logits with a temperature-scaled KL loss.

Same caveat as Phase 2 / 3 — this is **protocol-proof**, not quality-proof.
The real GPU run (set `FINOPS_BASE_MODEL` + a 7B+ teacher) follows the same
recipe.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

DEFAULT_TEACHER = os.getenv("FINOPS_TEACHER", "sshleifer/tiny-gpt2")
DEFAULT_STUDENT = os.getenv("FINOPS_STUDENT", "sshleifer/tiny-gpt2")


@dataclass
class DistillationConfig:
    teacher_model: str = DEFAULT_TEACHER
    student_model: str = DEFAULT_STUDENT
    output_dir: Path = field(default_factory=lambda: Path("./checkpoints/distill_phase6"))
    learning_rate: float = 1e-4
    num_epochs: int = 1
    batch_size: int = 1
    max_seq_length: int = 64
    temperature: float = 2.0
    seed: int = 42

    def as_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["output_dir"] = str(self.output_dir)
        return d


SYNTHETIC_PROMPTS = [
    "Apple lowered margin guidance for Q4 due to higher input costs.",
    "Microsoft raised revenue guidance citing strong cloud growth.",
    "Nvidia disclosed supply-chain risk affecting GPU shipments.",
    "Alphabet faces an antitrust complaint focused on default-search placement.",
    "Amazon announced same-day delivery in 12 metros.",
    "Tesla cut prices on Model Y in three core markets.",
    "Meta unveiled a new AI infrastructure initiative.",
    "Boeing posted a quarterly loss tied to 737 MAX delays.",
] * 4  # 32 examples — small enough for CPU smoke


def run_distillation(cfg: DistillationConfig | None = None) -> dict[str, Any]:
    """Run a tiny KD training loop end-to-end and return a metrics summary."""
    cfg = cfg or DistillationConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        import torch.nn.functional as F  # noqa: N812 — canonical PyTorch alias
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise ImportError("torch + transformers required.") from e

    torch.manual_seed(cfg.seed)

    logger.info(f"distill: teacher={cfg.teacher_model} student={cfg.student_model}")
    teacher_tok = AutoTokenizer.from_pretrained(cfg.teacher_model)
    if teacher_tok.pad_token is None:
        teacher_tok.pad_token = teacher_tok.eos_token

    teacher = AutoModelForCausalLM.from_pretrained(cfg.teacher_model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = AutoModelForCausalLM.from_pretrained(cfg.student_model)
    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.learning_rate)

    # KD loop: KL( student_softmax / T  ||  teacher_softmax / T )
    losses: list[float] = []
    student.train()
    for epoch in range(cfg.num_epochs):
        epoch_loss = 0.0
        for prompt in SYNTHETIC_PROMPTS:
            inputs = teacher_tok(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_seq_length,
                padding="max_length",
            )
            with torch.no_grad():
                teacher_out = teacher(**inputs)
            student_out = student(**inputs)

            T = cfg.temperature  # noqa: N806 — T is the standard KD temperature symbol
            t_logits = teacher_out.logits / T
            s_logits = student_out.logits / T
            t_probs = F.softmax(t_logits, dim=-1)
            s_log_probs = F.log_softmax(s_logits, dim=-1)
            loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (T * T)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
        losses.append(epoch_loss / len(SYNTHETIC_PROMPTS))
        logger.info(f"  epoch {epoch + 1}: avg KD loss = {losses[-1]:.4f}")

    summary = {
        "teacher_model": cfg.teacher_model,
        "student_model": cfg.student_model,
        "n_examples": len(SYNTHETIC_PROMPTS),
        "n_epochs": cfg.num_epochs,
        "temperature": cfg.temperature,
        "loss_per_epoch": losses,
        "final_loss": losses[-1] if losses else None,
        "checkpoint": str(cfg.output_dir),
    }
    (cfg.output_dir / "distill_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
