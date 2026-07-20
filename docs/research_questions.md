# Research Questions — finops-agent

This file is the *contract* for what the project must answer. Every ablation
table in `docs/results/` exists to address one of these. If a piece of work
doesn't help answer one of these RQs, it's scope creep.

---

## RQ1. Does LoRA fine-tuning improve structured financial signal extraction?

**Hypothesis:** A LoRA-fine-tuned 7B model produces JSON-valid, F1-correct
financial signals more often than the same base model used zero-shot.

**Method:**
- Generate ~1000–3000 (passage, ground_truth_json) pairs from FinQA + manual labels.
- Train LoRA adapters at r ∈ {8, 16, 32}.
- Evaluate on a held-out test split that the model never saw.

**Metrics:**
- JSON validity rate (fraction of outputs parsing into the schema)
- Per-field F1 (event_type, sentiment, ticker)
- Hallucination rate (fraction of outputs whose `evidence` field is *not* a substring of the source)

**Pass criterion:** ≥10 absolute-percentage-point F1 lift over zero-shot at any LoRA rank.

---

## RQ2. Does citation-faithfulness DPO reduce unsupported claims in QA?

**Hypothesis:** DPO/ORPO over (chosen_with_evidence, rejected_unsupported) pairs
reduces the rate of LLM-generated claims that are not actually supported by the
retrieved evidence.

**Method:**
- Generate ~1000–3000 preference pairs. `chosen` = answer cites correct evidence
  span. `rejected` = answer is plausible but cites a similar-but-wrong span (or
  hallucinates a citation).
- Train DPO on the SFT-fine-tuned model from RQ1.
- Evaluate against an SFT-only control on a held-out QA set.

**Metrics:**
- Claim support rate (fraction of atomic claims in answer supported by NLI verifier)
- Unsupported-claim rate
- Citation precision (fraction of cited spans that actually contain the claim)
- Helpfulness (LLM-as-judge or human eval)

**Pass criterion:** ≥30% relative reduction in unsupported-claim rate without
>5% absolute helpfulness drop.

---

## RQ3. Quality vs. cost frontier under inference quantization

**Hypothesis:** 4-bit quantization (NF4 / GPTQ / AWQ) and KV-cache quantization
preserve >90% of FP16 quality at >2× throughput and <50% VRAM, with the trade-off
worsening sharply at 3-bit and below.

**Method:**
- Benchmark FP16, bnb-8bit, bnb-4bit-NF4, GPTQ-4bit, AWQ-4bit (optional) — all
  on the same prompt set.
- Benchmark KV-cache dtypes: fp16, fp8, int4 (where supported).
- Measure on the same eval set used in RQ1+RQ2 so quality numbers are comparable.

**Metrics:**
- Latency (p50, p95) ms/request
- Throughput (tokens/sec)
- Peak VRAM (GB)
- Max usable context (tokens)
- Extraction F1 (RQ1 metric)
- Citation-faithfulness rate (RQ2 metric)

**Pass criterion:** identify ≥1 4-bit config with <5% F1 drop and <5% citation-
faithfulness drop vs. FP16 baseline. Honestly report which configs *do* break.

---

## RQ4. Vector-index quantization vs. retrieval recall

**Hypothesis:** PQ / OPQ / TurboQuant-inspired sketches preserve recall@5 within
2 percentage points of FP32 dense retrieval at 4–16× memory reduction.

**Method:**
- Build retrieval index in fp32 baseline + 4 quantized variants.
- Evaluate recall@k on the same QA eval set.
- Measure end-to-end answer quality (does compressed retrieval still let the
  LLM answer correctly?).

**Metrics:**
- recall@5, recall@20
- MRR
- Index memory footprint (MB)
- End-to-end QA accuracy under each retrieval config

**Pass criterion:** identify ≥1 quantization variant with <2pp recall@5 drop
at ≥4× memory reduction.

---

## RQ5. Quality-per-dollar Pareto frontier

**Hypothesis:** A small distilled student (1–2B params) at 4-bit quantization
with a quantized retrieval index can match or approach the LoRA-fine-tuned 7B
teacher's quality at substantially lower cost-per-answer.

**Method:**
- Distill the LoRA-fine-tuned 7B teacher (RQ1) into a 1–2B student via KD
  (CE + KL + hidden-state losses). Compare KD strategies.
- Sweep configs: {1.5B / 7B} × {fp16, 4bit} × {dense, PQ-retrieval} × {prompt_v1, prompt_v2}.
- Compute cost-per-answer using a transparent pricing model
  (tokens × per-token cost for hosted; GPU-hour × hourly rate / throughput for
  self-hosted).
- Plot the Pareto frontier: F1 + citation-faithfulness vs. cost.

**Metrics:**
- Composite quality score (weighted: 0.5 × F1 + 0.5 × citation-faithfulness)
- Cost per 1000 answers ($)
- Pareto-dominated count (how many configs does this beat?)

**Pass criterion:** find ≥1 configuration on the Pareto frontier that beats
the 7B FP16 teacher on cost while staying within 5% on quality.

---

## How RQs map to deliverables

| RQ | Phase | Deliverable file |
|---|---|---|
| RQ1 | Phase 2 | `docs/results/phase2.md` |
| RQ2 | Phase 3 | `docs/results/phase3.md` |
| RQ3 | Phase 4 | `docs/results/phase4.md` |
| RQ4 | Phase 5 | `docs/results/phase5.md` |
| RQ5 | Phase 6 | `docs/results/phase6.md` |

The final consolidated report — `docs/EVALUATION_REPORT.md` — assembles all five
into a single 10–15 page narrative with the headline Pareto plot.

---

## A note on rigor

Every result must be:

1. **Reproducible.** Every experiment runs from a `python scripts/...` invocation
   pinned to a specific config file. No "I made it work in a notebook once."
2. **Statistically honest.** Report confidence intervals where applicable. Don't
   claim a 1% F1 lift on a 200-example eval set as a real effect.
3. **Failure-tolerant.** A result of "DPO didn't help on this dataset" is a finding,
   not a failure. The paper *and* the resume bullet are stronger when you say it
   honestly.
