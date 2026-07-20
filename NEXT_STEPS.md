# NEXT_STEPS — finops-agent

The unblock plan to turn the two protocol-proven training loops (RQ1 LoRA, RQ2
citation-faithfulness DPO) into **realized quality numbers** on a 7B-class
model. Everything below is copy-pasteable. Hand it to future-you and execute
cold.

---

## Current blocker

**GPU.** Phases 2 and 3 are *wired and verified* on CPU, but their headline
quality claims cannot be measured on a laptop:

- **RQ1 (LoRA fine-tune):** the training loop runs end-to-end on `tiny-gpt2`
  (24 examples × 2 epochs in <2 s — see [`docs/results/phase2.md`](docs/results/phase2.md)),
  but `tiny-gpt2` is too under-parameterized to produce a meaningful F1 lift
  over the zero-shot Phase-1 baseline. The real comparison needs a 7B-class
  base.
- **RQ2 (citation DPO):** the DPO loop converges on a 12-pair synthetic set
  (reward-accuracy → 1.000 in 2 epochs — see [`docs/results/phase3.md`](docs/results/phase3.md)),
  but the *unsupported-claim-rate drop* it's supposed to deliver requires a
  real base model and a held-out citation-faithfulness eval set.

Phases 4 (int8 quant), 5 (vector quant), and 6 (Pareto) are **already measured
on CPU** and need no GPU. The Pareto aggregator already auto-ingests any new
JSON dropped into `docs/results/`, so the GPU runs below extend the headline
table with **zero code changes**.

Everything else (NF4/GPTQ/AWQ inference quant, KV-cache quant) is a *breadth*
follow-up gated behind the same GPU — listed at the bottom.

---

## Unblock plan

### Step 0 — Rent a GPU (one of these)

| Option | GPU | VRAM | ~$/hr | Good for |
|---|---|---|---|---|
| **RunPod** (recommended) | RTX 4090 | 24 GB | ~$0.40–0.70 | LoRA + DPO on a 7B at 4-bit; easiest setup |
| RunPod / Lambda | A100 40 GB | 40 GB | ~$1.10–1.80 | 7B at bf16, faster, headroom |
| Vast.ai | RTX 4090 / 3090 | 24 GB | ~$0.25–0.50 | cheapest; spot-priced |
| HF Spaces | T4 / A10G | 16–24 GB | ~$0.60–1.05 | if you want the *demo* on GPU too |

A single **RTX 4090 (24 GB)** is enough for both runs at 4-bit. Pick a PyTorch
template (PyTorch 2.x + CUDA 12.x).

### Step 1 — Set up the box

```bash
# On the rented box (Ubuntu + CUDA image):
git clone <your finops-agent remote> && cd finops-agent
python -m venv .venv && source .venv/bin/activate

# Runtime + quant extras (bitsandbytes etc.) — Linux/CUDA only
pip install -e ".[dev,quant]"

# Sanity: GPU visible?
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# (optional) so you don't re-download the 7B every restart
export HF_HOME=/workspace/.hf_cache
huggingface-cli login        # if the base model is gated
```

### Step 2 — RQ1: LoRA fine-tune on a real 7B base

The protocol is identical to the CPU smoke, but both the base model **and the
data** must change (per [`BUILD_PLAN.md`](BUILD_PLAN.md) Phase 2). FinQA is a
numerical-QA dataset and does not directly contain the event/sentiment schema
used by RQ1. Prepare a manually validated JSONL corpus using
`finops.data.training_records`; its loader enforces schema validity, verbatim
evidence, immutable provenance, unique IDs, and no identical passages across
train/dev/test splits.

```bash
export FINOPS_BASE_MODEL=Qwen/Qwen2.5-7B-Instruct

# Verify the loop still wires up on GPU (fast):
pytest tests/test_lora_finetune.py -m slow

# Drop to 4-bit + gradient checkpointing + r=8 if you hit OOM (see BUILD_PLAN
# "When you're stuck").
python - <<'PY'
import json
from pathlib import Path
from finops.data.training_records import load_extraction_records
from finops.llm_optimization.lora_finetune import (
    LoraTrainingConfig, run_lora_training,
)
records = load_extraction_records(Path("data/rq1_extraction.jsonl"))
train = [record.to_lora_example() for record in records if record.split == "train"]
cfg = LoraTrainingConfig(
    output_dir=Path("checkpoints/lora_phase2_real"),
    rank=8, num_epochs=3,
)
summary = run_lora_training(cfg, examples=train)
Path("docs/results/phase2_lora_real.json").write_text(json.dumps(summary, indent=2))
print(summary)
PY
```

Then score the fine-tuned adapter vs. the Phase-1 zero-shot baseline on the
frozen held-out `test` records using the existing
`evaluation/extraction_eval.py` (JSON validity + per-field F1 + hallucination
rate). Write the comparison to `docs/results/phase2_lora_real.json`.

- **Rough cost / time:** 7B LoRA at 4-bit on a 4090, ~512 examples × 3 epochs
  ≈ **0.5–1.5 hr** → **~$0.40–1.00**.

### Step 3 — RQ2: Citation-faithfulness DPO on the same base

```bash
export FINOPS_BASE_MODEL=Qwen/Qwen2.5-7B-Instruct

# Verify the loop on GPU:
pytest tests/test_dpo_alignment.py -m slow

python - <<'PY'
import json
from pathlib import Path
from finops.data.training_records import load_preference_records
from finops.llm_optimization.dpo_citation_alignment import (
    DPOTrainingConfig, run_dpo_training,
)
records = load_preference_records(Path("data/rq2_preferences.jsonl"))
train = [record.to_dpo_example() for record in records if record.split == "train"]
cfg = DPOTrainingConfig(output_dir=Path("checkpoints/dpo_phase3_real"), num_epochs=3)
summary = run_dpo_training(cfg, examples=train)
Path("docs/results/phase3_dpo_real.json").write_text(json.dumps(summary, indent=2))
print(summary)
PY
```

Then evaluate the DPO-aligned model's **unsupported-claim rate** before vs.
after, using `evaluation/citation_faithfulness.py` (claim split + verify). The
pre-registered methodology is in
[`docs/research_questions.md`](docs/research_questions.md). Write results to
`docs/results/phase3_dpo_real.json`.

- **Rough cost / time:** DPO on a 7B at 4-bit, ~300 pairs × 3 epochs
  ≈ **0.5–1 hr** → **~$0.40–0.70**.

### Step 4 — Re-aggregate the Pareto table (no GPU needed)

The aggregator picks up the two new JSONs automatically:

```bash
python -m finops.llm_optimization.quality_per_dollar
# rewrites docs/results/phase6_pareto.{md,json} with the RQ1/RQ2 rows included
```

- **Total GPU budget for the milestone: ~1.5–3 GPU-hours, ~$1–3.** Tear the
  box down the moment the JSONs are written and pulled back.

---

## Expected outputs

| File generated | Fills in which README/eval number |
|---|---|
| `docs/results/phase2_lora_real.json` (+ a short `phase2_lora_real.md`) | RQ1 row in [`EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md) — replaces "protocol-proof" with a real **F1 lift over zero-shot** |
| `docs/results/phase3_dpo_real.json` (+ a short `phase3_dpo_real.md`) | RQ2 row — replaces "protocol-proof" with a real **unsupported-claim-rate drop** (the README's chased headline) |
| `docs/results/phase6_pareto.{md,json}` (regenerated) | RQ5 — the 9-config table grows to include the real LoRA + DPO configs; Pareto frontier recomputed |
| README "Headline results" + "Why this is different" status column | RQ1/RQ2 flip from *wired · GPU pending* to **measured ✅**; the "Further results pending GPU run" italic line gets deleted |

---

## Definition of done

- [ ] `phase2_lora_real.json` exists and shows a **positive F1 lift** (or an
      honest null result — both are reportable) of the LoRA-fine-tuned 7B over
      the Phase-1 zero-shot extraction baseline on a held-out FinQA/TAT-DQA
      split.
- [ ] `phase3_dpo_real.json` exists and reports **unsupported-claim rate
      before vs. after DPO** on the citation-faithfulness eval set.
- [ ] `docs/EVALUATION_REPORT.md` RQ1 and RQ2 rows updated from
      "protocol-proof" to the measured numbers, with the source JSONs linked.
- [ ] `python -m finops.llm_optimization.quality_per_dollar` re-run; the Pareto
      table now includes the real LoRA + DPO configs.
- [ ] README badges/headline updated; the *"Further results pending GPU run"*
      italic line removed.
- [ ] GPU box torn down; total spend logged (target ≤ $3).

---

## Breadth follow-ups (same GPU, lower priority)

Per [`docs/results/phase4.md`](docs/results/phase4.md) and the
`benchmark_quant_variants()` GPU stub, once the box is up you can also fill the
RQ3 table beyond the CPU int8 floor:

- **NF4 / GPTQ / AWQ** inference quantization on the 7B — slot results into
  `quantization_bench.py:benchmark_quant_variants`, emit `phase4_gpu_quant.json`.
- **KV-cache quantization** for long-context — same harness, GPU runner.
- **HNSW / OPQ** vector-index variants (RQ4) — ~5-line addition to
  `vector_quantization_bench.py`; runs on CPU, no GPU needed.

These are not required for the milestone above; they widen the ablation grid.
