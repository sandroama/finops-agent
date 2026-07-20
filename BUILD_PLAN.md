# Build Plan — finops-agent (Project A+)

A 6-phase build plan. Each phase ends with a deliverable: a working sub-system **and** at least one ablation table that goes into the final evaluation report.

Time estimates assume part-time graduate-student pace (~10–15 hrs/week). Adjust upward if you're balancing coursework heavily.

---

## Phase 1 — Foundations ✅ COMPLETE

**Goal:** working ingestion + retrieval + extraction + agent baselines so every later phase has something to ablate against. **Done as of 2026-04-28 with 47 tests passing.**

- [x] Set up Python 3.12 environment, install deps via `pyproject.toml`
- [x] Configure `.env` with HF token; optionally OpenAI / Anthropic keys for baselines
- [x] Implement `src/finops/ingestion/sec_loader.py` — EDGAR puller via `sec-edgar-downloader`
- [x] Implement `src/finops/ingestion/chunker.py` — token-bounded semantic chunker with overlap
- [x] Implement `src/finops/retrieval/bm25_baseline.py` — pure BM25 baseline
- [x] Implement `src/finops/retrieval/dense.py` — sentence-transformer + in-memory NumPy index (BGE-small default)
- [x] Implement `src/finops/retrieval/hybrid.py` — Reciprocal Rank Fusion of BM25 + dense
- [x] Implement `src/finops/retrieval/reranker.py` — BGE cross-encoder reranker
- [x] Implement `src/finops/extraction/signal_schema.py` — Pydantic schemas for `FinancialSignal` + `ExtractionOutput`
- [x] Implement `src/finops/extraction/llm_backend.py` — `MockLLMBackend` + `OpenAIBackend` + `AnthropicBackend`
- [x] Implement `src/finops/extraction/prompts.py` + `extract_signals.py` — JSON-mode extraction with retry-on-invalid
- [x] Implement `src/finops/extraction/presets.py` — 8 curated, schema-labeled passages
- [x] Implement `src/finops/evaluation/extraction_eval.py` — JSON validity + per-field F1 + hallucination rate
- [x] Implement `src/finops/evaluation/retrieval_eval.py` — recall@k + MRR + hit@k for any retriever
- [x] Implement `src/finops/evaluation/citation_faithfulness.py` — claim split + token-overlap verification
- [x] Implement `src/finops/agent/orchestrator.py` — bounded ReAct loop with scripted/heuristic backends
- [x] Implement `src/finops/agent/audit_log.py` — append-only InMemory + JSONL sinks
- [x] Implement 4 agent tools: `doc_search`, `sql` (read-only SQLite), `code_exec` (AST-validated, sandboxed), `report` (HTML)
- [x] Wire FastAPI: `/v1/extract`, `/v1/qa`, `/v1/citations/verify`, `/v1/agent`, `/v1/agent/tools`, `/health`
- [x] Streamlit dashboard with 5 tabs: Pipeline · Agent · Ablations · Pareto · About
- [x] CI workflow on Python 3.11 + 3.12 (lint + format + tests)
- [x] **9 test modules · 52 fast + 3 slow at Phase-1 close** (per CHANGELOG 0.1.0; suite is now 19 modules · 101 tests)
- [x] `scripts/run_ingestion_smoke.py` — pulls real EDGAR filings
- [x] `scripts/run_extraction_smoke.py` — full 8-stage pipeline smoke

**Phase 1 deliverable:** ✅ working ingestion + chunker + BM25/dense/hybrid/reranker + extraction + 3 eval modules + 4-tool agent + audit log + FastAPI + Streamlit. **Smoke + tests green.** First retrieval recall@k / MRR / Hit@k baselines logged.

---

## Phase 2 — RQ1: LoRA Fine-Tune ✅ WIRED (CPU smoke; GPU run pending)

- [x] `src/finops/llm_optimization/lora_finetune.py` using PEFT + Transformers + TRL
- [x] Synthetic training-set generator (`make_synthetic_dataset`) so CI can exercise the loop
- [x] CPU-runnable smoke on `tiny-gpt2` — 24 examples × 2 epochs in <2s
- [x] `tests/test_lora_finetune.py` — 4 tests (3 fast + 1 slow training smoke)
- [x] `docs/results/phase2.md` — measured numbers from the smoke run
- [ ] **GPU run with a 7B base + a schema-labeled financial extraction corpus** — the leakage-audited JSONL contract is ready; real labels and compute remain blocked

**Deliverable:** ✅ Protocol-proof of LoRA training loop end-to-end on CPU, with the GPU recipe one env var away (`FINOPS_BASE_MODEL=Qwen/Qwen2.5-7B-Instruct`).

---

## Phase 3 — RQ2: Citation Faithfulness DPO ✅ WIRED (CPU smoke; GPU run pending)

- [x] `src/finops/agent/orchestrator.py` — bounded ReAct loop (delivered in Phase 1)
- [x] `src/finops/evaluation/citation_faithfulness.py` — heuristic verifier (Phase 1) + DeBERTa interface (Phase 5 ready)
- [x] `src/finops/llm_optimization/dpo_citation_alignment.py` using TRL's `DPOTrainer` 1.3+
- [x] `make_synthetic_preference_set()` — 12-pair synthetic preference set for the smoke
- [x] CPU-runnable smoke on `tiny-gpt2` — 12 pairs × 2 epochs in <3s
- [x] `tests/test_dpo_alignment.py` — 3 tests (2 fast + 1 slow training smoke)
- [x] `docs/results/phase3.md` — measured loss / rewards-margins / rewards-accuracies from the smoke

**Deliverable:** ✅ DPO training loop runs end-to-end on CPU; rewards/accuracies hit 1.000 in 2 epochs. Real claim-faithfulness evaluation against the GraphRAG predictions is the GPU follow-up.

---

## Phase 4 — RQ3: Inference Quantization ✅ COMPLETE (CPU floor measured)

- [x] `src/finops/llm_optimization/torch_quant_bench.py` — torch dynamic int8 on `all-MiniLM-L6-v2`
  - fp32 vs int8 (qnnpack engine)
  - p50 / p95 latency · model bytes · hidden-state-mean fingerprint overlap
- [x] `src/finops/llm_optimization/quantization_bench.py` — generic harness; GPU stub for NF4/GPTQ/AWQ
- [x] **47.5% memory reduction at 0.989 fingerprint overlap** on `all-MiniLM-L6-v2`
- [x] `docs/results/phase4.md` — measured numbers + honest interpretation

**Deliverable:** ✅ CPU-runnable quantization bench reports real latency/size/quality numbers. NF4/GPTQ/AWQ paths slot into `quantization_bench.py:benchmark_quant_variants` for GPU runs.

---

## Phase 5 — RQ4: Vector-Index Quantization ✅ COMPLETE

- [x] `src/finops/llm_optimization/vector_quantization_bench.py` — real FAISS index variants
  - flat fp32 baseline · ScalarQuantizer (int8) · IVF-PQ at m=8/16/32
- [x] 16 base docs × 20 paraphrases = 320-vector corpus on real BGE-small embeddings
- [x] **192× memory reduction at recall@10 parity** (IVF-PQ m=8 vs flat fp32; abs. recall 0.375, n=16)
- [x] `docs/results/phase5.md` — measured numbers + honest interpretation

**Deliverable:** ✅ Real FAISS IVF-PQ + ScalarQuantizer benchmarks; the headline 192× compression at 0.38 recall@10 ties exactly with flat fp32.

---

## Phase 6 — RQ5 + Distillation: Quality-per-Dollar ✅ COMPLETE

- [x] `src/finops/llm_optimization/distillation/student_train.py` — KD training loop (CE+KL with temperature)
- [x] CPU-runnable smoke on `tiny-gpt2` teacher → `tiny-gpt2` student
- [x] `src/finops/llm_optimization/quality_per_dollar.py` — Pareto aggregator
  - Reads every per-phase JSON; auto-builds the 9-config Pareto table
  - Marks dominated vs. Pareto-frontier configs
  - Writes `phase6_pareto.md` + `phase6_pareto.json`
- [x] `tests/test_quality_per_dollar.py` — 4 fast tests
- [x] `docs/EVALUATION_REPORT.md` — consolidates all 5 RQ tables

**Deliverable:** ✅ A 9-config quality-per-dollar Pareto table + a consolidated evaluation report. Future GPU JSONs (e.g. `phase2_lora_real.json`) drop in without code changes.

---

## Continuous tasks (across all phases)

- [ ] Add tests in `tests/` as you implement each module
- [ ] Track every experiment with W&B (tag with the relevant RQ)
- [ ] Keep the `docs/EVALUATION_REPORT.md` updated phase-by-phase — don't leave it for the end
- [ ] Push to GitHub at every phase boundary (don't lose work)

---

## When you're stuck

- **OOM during LoRA training:** drop to 4-bit base model + gradient checkpointing + LoRA-r=8.
- **Eval set is too easy / too hard:** swap FinQA for TAT-DQA or ConvFinQA (different difficulty profiles).
- **DPO not converging:** likely the preference pairs are too easy or too hard. Manually label 50 pairs, train, then iterate.
- **Quantization breaks at 4-bit:** that's a finding! Report where it broke and at what context length. The honest result is more impressive than a fake "everything works."

---

## What "done" looks like

A `EVALUATION_REPORT.md` with 5 ablation tables (one per RQ), a Pareto plot, an honest failure analysis, and a working hosted demo. That's the artifact recruiters click on. That's what gets you the interview.
