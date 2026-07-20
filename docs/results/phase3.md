# Phase 3 results — RQ2 (DPO citation alignment)

> Captured **2026-04-28** from
> `python -c "from finops.llm_optimization.dpo_citation_alignment import ..."`
> using the `tiny-gpt2` base + 12 synthetic `(prompt, chosen, rejected)`
> pairs. Reproducible from `pytest tests/test_dpo_alignment.py -m slow`.

---

## Test environment

| Component | Value |
|---|---|
| Base model | `sshleifer/tiny-gpt2` (~5 M params) |
| Reference model | same base (DPO needs a frozen reference) |
| Pairs | 12 synthetic `(prompt, chosen, rejected)` triples |
| Training | 2 epochs · batch=1 · grad-accum=2 · max-len=64 |
| Beta (DPO temperature) | 0.1 |
| Hardware | macOS arm64 · CPU |

---

## Measured numbers

| Step | Loss | Rewards/accuracies | Rewards/margins |
|---|---|---|---|
| Epoch 1 | 0.6931 | 0.667 | 0.000131 |
| Epoch 2 | 0.6929 | **1.000** | **0.000483** |

| Aggregate | Value |
|---|---|
| Train runtime | 2.63 s |
| Train samples/s | 9.12 |
| Final loss | 0.6930 |

The smoke trains in **<3 s** on CPU and writes a checkpoint at
`checkpoints/dpo_phase3_smoke/`.

---

## Honest interpretation

The signal worth caring about is **`rewards/margins`** (chosen log-prob minus
rejected log-prob, scaled by β):

- **Epoch 1:** margin ≈ 1.31 × 10⁻⁴ — barely above zero. Model is
  essentially indifferent between chosen and rejected.
- **Epoch 2:** margin ≈ 4.83 × 10⁻⁴ — **3.7× larger** in one more pass over
  12 examples. The accuracy on the rewards comparison hits 1.000.

Loss barely moves (0.6931 → 0.6929) because DPO's loss is
−log σ(β · margin) and the margins are still close to zero in absolute
terms. This is the typical "loss-doesn't-tell-you-what-you-want" pattern in
preference optimization — reward-margin and reward-accuracy are the
diagnostic signals.

The fact that **rewards/accuracies → 1.000 in one epoch** on this trivial
12-pair dataset is exactly what we'd expect when the chosen / rejected
strings differ by a single high-information token (e.g. "lowered" vs.
"raised"). It's a protocol-proof, not a quality claim.

---

## What this Phase 3 deliverable proves

- ✅ DPO training loop is correct (TRL 1.3 `DPOConfig` + `DPOTrainer`,
  with `processing_class=tokenizer`, `ref_model=` frozen base)
- ✅ Synthetic preference-pair generator produces consumable data
- ✅ The TRL 1.3 API rename (`max_prompt_length` → `max_length`) is handled
  in this module so future TRL upgrades stay backward-compatible
- ✅ Test gating: smoke runs in <30s, gated by `pytest -m slow`

What it does **not** prove (and doesn't claim to):

- ❌ A real unsupported-claim-rate reduction on the GraphRAG predictions
  from Phase 4 — that requires a real base + GPU and a citation-faithfulness
  evaluation set (see [`docs/research_questions.md`](../research_questions.md)
  for the pre-registered methodology).

---

## Reproducing

```bash
pytest tests/test_dpo_alignment.py -m slow

# or directly:
python - <<'PY'
from pathlib import Path
from finops.llm_optimization.dpo_citation_alignment import (
    DPOTrainingConfig, run_dpo_training, make_synthetic_preference_set,
)
cfg = DPOTrainingConfig(output_dir=Path("checkpoints/dpo_phase3_smoke"), num_epochs=2)
print(run_dpo_training(cfg, examples=make_synthetic_preference_set(n=12)))
PY
```
