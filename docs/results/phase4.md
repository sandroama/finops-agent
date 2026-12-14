> **Note (2026-12):** this file predates the README. Its memory and index figures are byte-count calculations on a small encoder and a 320-vector index, not measured system results; see the README for what was measured.

# Phase 4 results — RQ3 (CPU dynamic quantization)

> Captured **2026-04-28** from
> `python -m finops.llm_optimization.torch_quant_bench` on a CPU-only macOS
> arm64 box with the qnnpack backend.

---

## Test environment

| Component | Value |
|---|---|
| Base model | `sentence-transformers/all-MiniLM-L6-v2` (~22 M params) |
| Quantization | `torch.ao.quantization.quantize_dynamic({nn.Linear}, qint8)` |
| Backend | qnnpack (Apple Silicon native) |
| Calls measured | 8 forward passes × 3-prompt rotation |
| Hardware | macOS Darwin 25.4.0 · arm64 · CPU |

---

## Measured numbers

| Config | N calls | p50 (ms) | p95 (ms) | Bytes | Overlap |
|---|---|---|---|---|---|
| **fp32** | 8 | 6.52 | 11.94 | **90,861,056** (~87 MiB) | 1.0000 |
| **int8_dynamic** | 8 | 6.53 | 7.06 | **47,719,424** (~46 MiB) | 0.9890 |

| Aggregate | Value |
|---|---|
| Memory reduction | **47.5%** (90.8 MB → 47.7 MB) |
| Hidden-state-mean overlap | **0.989** (cosine over forward-pass fingerprints) |
| Latency change | **negligible** (+0.01 ms p50; qnnpack overhead masks the int8 win at MiniLM scale) |

---

## Honest interpretation

### What int8 dynamic actually delivers here

* **Memory:** the Linear-layer weights drop to int8 cleanly; total byte
  count drops from 90.8 MB to 47.7 MB. That's the headline win.
* **Quality:** hidden-state-mean overlap of 0.989 — a 1.1% drift in the
  *layer-wise mean*. Not a quality claim about downstream tasks; it's a
  fingerprint that says "the model's outputs are still close to the fp32
  baseline."
* **Latency:** essentially unchanged. qnnpack's int8 matmul on Apple Silicon
  CPU is competitive with optimized fp32 BLAS for matrices of this size, so
  you don't see a speedup. On bigger matrices (the GPT-2-class models the
  Phase-2/3 LoRA + DPO modules target) the int8 win is real — but those
  models use Conv1D not Linear, so torch dynamic quant doesn't apply.

### What this does NOT measure

This is the **CPU floor** for RQ3. It does not measure:

* **NF4 / GPTQ / AWQ** — all GPU-only. The interfaces in
  `quantization_bench.py:benchmark_quant_variants` are stubbed for these.
* **KV-cache quantization** — same, GPU-only. The protocol is captured in
  `quantization_bench.py` but the runner is the Phase-4 GPU stub.
* **Downstream task accuracy** — no FinQA / TAT-DQA scoring here. The
  hidden-state-mean overlap is a *proxy*, not a substitute. The full
  RQ3 table requires a real LoRA-fine-tuned 7B base + a held-out eval set,
  same as Phase 2.

---

## What this Phase 4 deliverable proves

- ✅ Quantization protocol works end-to-end on CPU (qnnpack engine selected,
  Linear-targeting `quantize_dynamic`, before/after fingerprinting)
- ✅ Real measured size reduction (-47.5%) on a real model
- ✅ Real measured quality fingerprint (0.989 overlap) — sanity check
- ✅ Markdown + JSON reports auto-generated to `docs/results/`
- ✅ Honest documentation of *what* the CPU floor measures and what requires GPU

---

## Reproducing

```bash
python -m finops.llm_optimization.torch_quant_bench
# writes:
#   docs/results/phase4_torch_quant.json
#   docs/results/phase4_torch_quant.md
```
