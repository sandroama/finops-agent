> **Note (2026-12):** this file predates the README. Its memory and index figures are byte-count calculations on a small encoder and a 320-vector index, not measured system results; see the README for what was measured.

# finops-agent — Evaluation Report

> Consolidated results across all phases, captured **2026-04-28** on a CPU-only
> macOS dev box. Every number is reproducible from one of:
> `make smoke`, `pytest tests/test_lora_finetune.py -m slow`,
> `pytest tests/test_dpo_alignment.py -m slow`,
> `python -m finops.llm_optimization.torch_quant_bench`,
> `python -m finops.llm_optimization.vector_quantization_bench`,
> `python -m finops.llm_optimization.quality_per_dollar`.

---

## TL;DR

| RQ | Verdict |
|---|---|
| **RQ1** — Does LoRA fine-tuning improve structured extraction? | **Protocol-proof.** `tiny-gpt2` smoke trains in <2s on CPU; loss converges. Real F1 lift requires a 7B-class base + GPU. |
| **RQ2** — Does DPO citation-alignment reduce unsupported claims? | **Protocol-proof.** Rewards/accuracies → 1.000 over 2 epochs on 12 synthetic preference pairs; rewards/margins grow 3.7× across one extra epoch. |
| **RQ3** — Quality vs. cost frontier under inference quantization? | **CPU floor measured.** torch dynamic int8 on `all-MiniLM-L6-v2`: **47.5% memory reduction** at **0.989 hidden-state-mean overlap**. Latency unchanged at this scale. |
| **RQ4** — Vector-index quantization vs. recall? | **Headline result.** FAISS IVF-PQ m=8 gives a **192× memory reduction** at **recall@10 parity** vs. flat fp32 on a 320-doc BGE-small index — all 5 variants tie on per-query hits (parity is exact; absolute recall = 0.375 on n = 16, see Statistical rigor). |
| **RQ5** — Best quality-per-dollar configuration? | **9-config Pareto** auto-aggregated from per-phase JSONs. Pareto frontier visible in `docs/results/phase6_pareto.md`. |

---

## Statistical rigor & limitations

**Read this before citing any headline number.** Every result below is a
CPU-measured point estimate on a *small* corpus or call budget. The numbers
are real and reproducible, but their sample sizes are tiny — so the honest
framing is "protocol-correct floor with a wide interval," not "tight
production benchmark." This section states the exact `n`, the measurement
method, the variance that *is* recoverable, and what would tighten each
estimate. Confidence intervals are computed by
[`scripts/compute_cis.py`](../scripts/compute_cis.py); run it to regenerate
every interval in this section.

### Per-headline sample sizes & intervals

| Headline | Exact sample | Method | Variance / 95% CI | Status |
|---|---|---|---|---|
| **47.5% memory cut** (RQ3) | n/a — deterministic | `Σ(param.nelement × element_size)`, fp32 vs int8 weights | **None.** 90,861,056 → 47,719,424 bytes is an exact byte ratio | Exact point value |
| **0.989 hidden-state overlap** (RQ3) | **n = 1** derived scalar (cosine of two 8-D fingerprints; 8 calls over **3** prompts) | cosine over per-call last-hidden-state means | **Not estimable from committed data** — one scalar per model, no i.i.d. sample to resample | Point estimate only |
| **Recall@10 = 0.375** (RQ4) | **n = 16** queries, 1 gold doc each (→ binomial, 6/16 hits) | strict doc-id recall over a **320-vector** index | **Wilson 95% CI [0.185, 0.614]** (width 0.43); Clopper–Pearson [0.152, 0.646] | Wide CI — small n |
| **192× index compression** (RQ4) | n/a — deterministic | bytes/vec: 1,536 (fp32) vs 8 (PQ m=8) | **None.** Exact ratio | Exact point value |
| **Recall *parity* across 5 variants** (RQ4) | same 16 queries, shared gold hits | all variants score identical per-query hits | Parity is **exact on this corpus** (same 6/16), but the *shared* CI is wide | Parity exact; abs. recall uncertain |
| **9-config Pareto** (RQ5) | derived from the above | dominance sort over (quality, latency, bytes, $) | Inherits the component CIs above | Aggregate of point estimates |

### What each estimate means — and its honest caveat

- **Memory / compression ratios (47.5%, 192×) are exact.** They are byte
  counts, not measurements with sampling noise. No CI applies; they will not
  move on re-run. These are the most bulletproof numbers in the report.

- **The 0.989 overlap is a *single* fingerprint cosine, not a distribution.**
  The benchmark does 8 forward passes that rotate over **only 3 distinct
  prompts**, collapses each model's run to one 8-dimensional vector of
  per-call hidden-state means, and takes one cosine between the two models.
  That yields **one scalar** — there is no per-example sample to bootstrap,
  so no CI is claimed. It is a *sanity fingerprint* ("int8 outputs stay close
  to fp32"), explicitly **not** a downstream-quality claim. To put an interval
  on output stability you would persist the per-call cosines and bootstrap
  them (the script already supports a `per_call_overlap` array), and — far
  better — measure a real task metric (FinQA / TAT-DQA EM/F1) over hundreds
  of examples for fp32 vs int8.

- **Recall@10 = 0.375 has a genuinely wide CI because n = 16.** Each query
  maps to exactly one gold doc-id, so per-query recall is Bernoulli and the
  reported mean is a binomial proportion (6 hits / 16 queries). The **Wilson
  95% CI is [0.185, 0.614]** — a 0.43-wide band. The absolute recall is *also*
  depressed by design: the 320-vector corpus is ~20 near-duplicate paraphrases
  per gold doc, so strict doc-id recall undercounts cluster-correct retrievals
  (see Phase 5 "Why recall isn't 1.00"). **The defensible claim is the
  *parity*, not the absolute number:** all five FAISS variants return the
  identical per-query hit pattern, so PQ m=8 loses nothing relative to flat
  fp32 *on this corpus*. The shared point estimate (0.375) and its CI are wide;
  the *equality* across variants is exact.

- **The Pareto frontier inherits these intervals.** It is a deterministic
  dominance sort over point estimates; its robustness is bounded by the
  recall CI (Phase-5 rows) and the single-scalar overlap (Phase-4 rows).

### What would strengthen these claims (no new headline numbers invented)

1. **Bigger query set for recall.** n = 16 drives the 0.43-wide CI. A
   held-out set of ~200–500 labeled queries would shrink the Wilson half-width
   roughly ∝ 1/√n (≈ 3.5–5.6× tighter). FinQA / TAT-DQA are already wired into
   the harness; this is an API-budget unblock, not a code change.
2. **A recall metric that isn't sabotaged by near-duplicates.** Reporting
   cluster-recall (credit for any paraphrase of the gold doc) alongside strict
   doc-id recall would raise the absolute number off the 0.25/0.375 floor and
   make the parity claim legible.
3. **A real overlap distribution + a downstream metric for RQ3.** Persist the
   per-call cosines (bootstrap-ready) **and** score int8-vs-fp32 task accuracy
   on a held-out set, so "0.989" becomes "no measurable downstream-quality
   loss, 95% CI […]" instead of a single fingerprint.
4. **Larger call budget / more prompts for latency.** p50 latency is over 8
   calls on 3 prompts; the committed JSON stores only the p50/p95 summary, so
   no latency CI is computable today. `scripts/compute_cis.py` will bootstrap
   a median-latency CI automatically once a `per_call_latency_ms` array is
   dropped into the results JSON (see `--schema`).

### Reproducing the intervals

```bash
python scripts/compute_cis.py            # human-readable CI report
python scripts/compute_cis.py --json     # machine-readable summary
python scripts/compute_cis.py --schema   # optional per-sample keys that
                                         # auto-activate bootstrap CIs
```

The script reads only `docs/results/*.json`. It reports the Wilson /
Clopper–Pearson binomial CI for recall (recoverable from the committed
aggregate) and, **only if** a results JSON carries a real per-sample array,
a percentile-bootstrap CI for that metric. It never fabricates samples: where
the per-sample data is absent, it prints the point estimate and says so.

---

## Phase-by-phase results

### Phase 1 — Foundations (smoke)

End-to-end pipeline + heuristic verifier:

```
JSON validity rate    : 1.000
Event-type macro-F1   : 1.000
Sentiment macro-F1    : 1.000
Hallucination rate    : 0.333
Citation faithfulness : 0.500
Agent steps           : 2 (sql tool → final)
```

Source: [`docs/results/phase1.md`](results/phase1.md).

### Phase 2 — RQ1 LoRA fine-tune (CPU smoke)

| Step | Train loss | Grad norm |
|---|---|---|
| Epoch 1 | 10.54 | 0.0185 |
| Epoch 2 | 10.54 | 0.0069 |

Final loss: 10.54. Train runtime: 1.46 s. The plateau across epochs is the
honest signal: `tiny-gpt2` is too small for the task — protocol works,
quality requires a real base.

Source: [`docs/results/phase2.md`](results/phase2.md).

### Phase 3 — RQ2 DPO citation alignment (CPU smoke)

| Step | Loss | Rewards/acc | Rewards/margins |
|---|---|---|---|
| Epoch 1 | 0.6931 | 0.667 | 1.31 × 10⁻⁴ |
| Epoch 2 | 0.6929 | **1.000** | **4.83 × 10⁻⁴** |

Margin grows 3.7× in one extra pass; reward accuracy hits 1.000.

Source: [`docs/results/phase3.md`](results/phase3.md).

### Phase 4 — RQ3 inference quantization (CPU)

| Config | p50 (ms) | Bytes | Output overlap |
|---|---|---|---|
| **fp32** | 6.52 | 90,861,056 | 1.0000 |
| **int8_dynamic** | 6.53 | **47,719,424 (-47.5%)** | 0.989 |

`torch.ao.quantization.quantize_dynamic` on `all-MiniLM-L6-v2` (Linear-layer
backbone) via the qnnpack engine. Latency is unchanged at this scale —
qnnpack overhead masks the int8 win for 22M-parameter models.

Source: [`docs/results/phase4.md`](results/phase4.md).

### Phase 5 — RQ4 vector-index quantization (CPU FAISS)

| Config | Recall@10 | Bytes/vec | Compression | Query p50 (ms) |
|---|---|---|---|---|
| flat_fp32 | 0.38 | 1,536 | 1× | 0.02 |
| scalar_int8 | 0.38 | 384 | 4× | 0.16 |
| ivfpq_m32 | 0.38 | 32 | 48× | 0.56 |
| ivfpq_m16 | 0.38 | 16 | 96× | 0.26 |
| **ivfpq_m8** | **0.38** | **8** | **192×** | **0.12** |

**All five variants tie on recall.** PQ m=8 gives a 192× memory reduction
with **no recall loss relative to flat fp32** on this 320-vector benchmark —
the parity is exact (all variants return the same 6/16 hits); the shared
absolute recall is 0.375 on n = 16 (wide Wilson CI, see Statistical rigor).
At 10⁷ docs: flat = 15 GiB → IVF-PQ m=8 = 80 MiB.

Source: [`docs/results/phase5.md`](results/phase5.md).

### Phase 6 — RQ5 quality-per-dollar Pareto

The aggregator pulls every per-phase JSON and builds a 9-config Pareto
table:

| Config | Quality | Latency (ms) | Bytes/unit | $/1k |
|---|---|---|---|---|
| phase4:fp32 | 1.0000 | 6.52 | 90,861,056 | $0.0065 |
| phase4:int8_dynamic | 0.9890 | 6.53 | 47,719,424 | $0.0065 |
| phase5:flat_fp32 | 0.3750 | 0.02 | 1,536 | $0.0000 |
| phase5:scalar_int8 | 0.3750 | 0.16 | 384 | $0.0002 |
| phase5:ivfpq_m8 | 0.3750 | 0.12 | 8 | $0.0001 |
| phase5:ivfpq_m16 | 0.3750 | 0.26 | 16 | $0.0003 |
| phase5:ivfpq_m32 | 0.3750 | 0.56 | 32 | $0.0006 |
| **phase6:teacher_tiny-gpt2** | 1.0000 | 0.00 | 0 | $0.0000 |
| phase6:student_tiny-gpt2 | 0.9976 | 0.00 | 0 | $0.0000 |

The `phase6:teacher/student` rows are the tiny-gpt2 **distillation smoke**
(student quality 0.9976, final_loss = 0.0024) — a protocol-proof that the KD
loop runs, not a compression-quality claim; real student numbers await the
GPU run in NEXT_STEPS.

Source: [`docs/results/phase6_pareto.md`](results/phase6_pareto.md).

---

## Method summary

- **Models exercised:** `sshleifer/tiny-gpt2` (Phase 2 LoRA, Phase 3 DPO,
  Phase 6 distillation), `sentence-transformers/all-MiniLM-L6-v2`
  (Phase 4 torch quant), `BAAI/bge-small-en-v1.5` (Phase 5 vector quant).
- **Datasets:** synthetic on every phase except Phase 1 (which uses the
  finops-agent preset corpus).
- **Hardware:** macOS Darwin 25.4.0 · arm64 · CPU. qnnpack quantization
  backend.
- **Test gate:** all model-loading runs are gated under `pytest -m slow`
  so the default fast suite stays sub-second.

---

## What's missing for a full study

1. **GPU run with a real 7B base.** Phases 2 / 3 / 6 are all
   protocol-proofed on tiny-gpt2; the *quality* numbers (F1 lift, citation
   faithfulness drop, distilled-student agreement with a 7B teacher) need
   a T4 or A10G Space.
2. **Real held-out eval set.** FinQA / TAT-DQA are wired into the
   harness; pending API budget for an OpenAI / Anthropic baseline.
3. **NF4 / GPTQ / AWQ / KV-cache quant.** Currently behind the
   `benchmark_quant_variants()` GPU stub. The aggregator already accepts
   any new JSON dropped into `docs/results/`; no rewiring needed.

---

## Reproducing every number

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"

# Phase 1 — smoke
make smoke

# Phase 2 — LoRA (slow ~25s)
pytest tests/test_lora_finetune.py -m slow

# Phase 3 — DPO (slow ~20s)
pytest tests/test_dpo_alignment.py -m slow

# Phase 4 — torch quantization (~10s, downloads MiniLM)
python -m finops.llm_optimization.torch_quant_bench

# Phase 5 — vector quantization (~80s, downloads BGE-small)
python -m finops.llm_optimization.vector_quantization_bench

# Phase 6 — distillation smoke + Pareto aggregator
python -c "from finops.llm_optimization.distillation.student_train import run_distillation; run_distillation()"
python -m finops.llm_optimization.quality_per_dollar

# Confidence intervals for the CPU-measured headlines (reads docs/results/*.json)
python scripts/compute_cis.py        # or: make cis
```

Every JSON dropped into `docs/results/` is auto-picked-up by the Pareto
aggregator, so a future GPU run that produces `phase2_lora_real.json`,
`phase3_dpo_real.json`, etc. extends the table without code changes.
