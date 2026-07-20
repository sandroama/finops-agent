# Changelog

All notable changes to **finops-agent** will be documented here.

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Hardening pass 3 (2026-07-18)

- **Fixed** the degenerate RQ5 Pareto frontier in
  `llm_optimization/quality_per_dollar.py`: the tiny-gpt2 distillation rows
  (latency=0, cost=$0 — protocol-proof placeholders) previously dominated
  every measured config across incomparable quality metrics. Dominance is now
  computed **per phase** (quality metrics don't compare across phases), uses
  bytes/unit as a fourth axis (so IVF-PQ's 192× memory cut shows on the
  frontier), and degenerate rows are flagged `n/a` and can neither dominate
  nor appear on the frontier. `phase6_pareto.{md,json}` regenerated; 4 new
  fast tests.
- **Removed** unused `mlflow` / `wandb` from `pyproject.toml` dependencies
  (zero imports anywhere in `src/`, `tests/`, `scripts/`, `dashboard/`).
- **Fixed** `hf_space/requirements.txt`: was `-e ..[ui]`, which breaks when
  pip's context is the Space repo root and drags in the full training stack;
  replaced with the demo's actual third-party surface (streamlit, pandas,
  loguru, pydantic, rank-bm25) — the `finops` package is imported from source
  via `sys.path` in `hf_space/app.py`.
- **Added** `INTERVIEW_NOTES.md` (private prep — 30-second story, per-headline
  derivations traced to source JSONs and commands, weakest-point Q&A).

### Hardening pass 2 (2026-07-15)

- **Fixed** `evaluation/retrieval_eval.py`: examples with an empty
  `relevant_chunk_ids` set were skipped from the numerators but still counted
  in the denominator, silently deflating recall@k / MRR / hit@k. Unscoreable
  examples are now excluded from `n_examples` entirely; regression test added
  (`test_empty_gold_examples_do_not_deflate_metrics`). No committed result is
  affected — the phase-1 smoke and all prior evals use non-empty gold sets.
- **Tests** for the leakage-audited training-data contract
  (`finops.data.training_records`), which previously covered only 2 of its
  rejection paths: non-verbatim evidence, case/whitespace-normalized evidence
  acceptance, duplicate `source_id`, `gold.source_id` mismatch, unknown split,
  identical chosen/rejected, and the `to_lora_example` / `to_dpo_example`
  conversions (+8 fast tests total across the two modules).
- **`make test-fast`** target added — the documented fast profile
  (`pytest -m "not slow"`) now has a Make entry point; the pyproject `slow`
  marker text no longer claims the tests are "skipped by default" (they never
  were — `make test` runs them).
- Note for the record: the `finops-ingest` / `finops-extract` / `finops-eval`
  console scripts (`src/finops/cli/`) and `src/finops/data/training_records.py`
  landed in the previous uncommitted pass without a CHANGELOG entry.
- Suite is now **19 modules · 101 tests (95 fast + 6 slow)**; fast subset
  95 passed in ~6 s. Counts reconciled in README, `docs/DEVELOPMENT.md`, and
  `BUILD_PLAN.md`.
- Verifier follow-up (same day): the reconciliation missed two README spots —
  the tests badge (still "93 collected / 87 fast") and the repo-layout line
  ("18 modules"); both corrected to 101 collected / 95 fast + 6 slow /
  19 modules. All other claims re-verified against a fresh run
  (95 passed, 6 deselected) and the `docs/results/*.json` sources.
- Second verifier pass (same day): the README **eval badge** claimed
  "RQ1–RQ5 measured", contradicting the report it links to —
  `docs/EVALUATION_REPORT.md` labels RQ1 (LoRA F1 lift) and RQ2 (DPO
  unsupported-claim drop) **protocol-proof**, not measured, and both are
  GPU-blocked per NEXT_STEPS. Badge corrected to "RQ3–RQ5 measured ·
  RQ1–RQ2 protocol-proof". Re-verified independently: 95 passed / 6
  deselected / 101 collected, `ruff check` clean, `make smoke` green,
  and the Phase-5 recall/n figures trace to `phase5_vector_quant.json`
  (recall@10 = 0.375, n_queries = 16).

### Docs consistency pass (2026-07-15)

- Verified suite: **18 test modules · 88 tests (82 fast + 6 slow), all passing**
  (the 2026-06-02 entry's "17 modules · 82 collected" predated
  `tests/test_results_consistency.py`, which pins the headline numbers to the
  committed `docs/results/*.json` and added 6 fast tests).
- `docs/results/phase5.md` — corrected the hand-written MRR@10 column to match
  the source `phase5_vector_quant.json`: 0.09 for flat_fp32/scalar_int8 vs 0.23
  for the IVF-PQ variants (they do **not** tie on MRR; recall parity is
  unchanged). Headline text updated accordingly.
- Stale test counts fixed in README (repo layout), `docs/DEVELOPMENT.md`, and
  `BUILD_PLAN.md`; `BUILD_PLAN.md` Phase-5 line now carries the same
  recall-parity qualifier as the README/eval report.

### Statistical rigor (2026-06-02)

- `scripts/compute_cis.py` — confidence-interval reporter for the CPU-measured
  headlines. Computes the Wilson / Clopper–Pearson binomial CI for recall@10
  (recoverable from the committed `phase5_vector_quant.json` aggregate, since
  per-query recall is Bernoulli over n=16 queries) and a percentile-bootstrap
  CI for any metric **only when** a results JSON carries a real per-sample
  array (forward-compatible schema via `--schema`). Never fabricates samples.
- `docs/EVALUATION_REPORT.md` — new **Statistical rigor & limitations** section
  giving exact `n` / methodology / 95% CI per headline, and a condensed
  version near the README headline table. The 0.989 overlap is documented as a single
  fingerprint cosine (no CI), recall@10 = 0.375 as a binomial with Wilson 95%
  CI [0.185, 0.614] on n=16, and the byte ratios (47.5% / 192×) as exact.
- `tests/test_compute_cis.py` + `tests/test_vector_quant_bench.py` +
  `tests/test_torch_quant_bench.py` — unit tests for the CI math and the two
  measured headlines' helper code paths (recall@k, byte/size accounting,
  fingerprint cosine, corpus expansion). **Test count as of this entry:
  17 modules · 82 collected (76 fast + 6 slow)** (superseded — see the
  2026-07-15 consistency pass above). The one `quantize_dynamic` test is marked
  `slow` because torch's native quantized backend can conflict with faiss's
  OpenMP runtime in the same interpreter on macOS arm64.

### Documentation (2026-05-05)

- `docs/USAGE.md` — practical cookbook (setup, smoke, curl examples for all 6 endpoints, phase-reproduction recipes).
- `docs/API.md` — human-readable companion to `openapi.json` covering every endpoint with request/response schemas.
- `docs/DEVELOPMENT.md` — repo layout, agent-tool / LLM-backend extension guides, common debug paths.

### Phase-2 prep (RQ1 — LoRA fine-tune)

- `llm_optimization/lora_finetune.py` — runnable LoRA training loop
  (CPU smoke with `tiny-gpt2`; GPU run via `FINOPS_BASE_MODEL=Qwen/Qwen2.5-7B-Instruct`).
- `llm_optimization/quantization_bench.py` — CPU-runnable backend latency
  benchmark + a Phase-4 stub for the FP16/int8/int4/KV-quant table.

---

## [0.1.0] — 2026-04-28 — Phase 1 complete

### Added — retrieval

- `retrieval/dense.py` — sentence-transformer + NumPy in-memory index (BGE-small default).
- `retrieval/hybrid.py` — Reciprocal Rank Fusion of BM25 + dense.
- `retrieval/reranker.py` — BGE cross-encoder reranker.

### Added — evaluation

- `evaluation/citation_faithfulness.py` — claim split + token-overlap verifier.
- `evaluation/retrieval_eval.py` — recall@k / MRR / hit@k for any retriever.

### Added — agent

- `agent/orchestrator.py` — bounded ReAct loop with `ScriptedAgentBackend` +
  `HeuristicAgentBackend` (and an `AgentBackend` interface for Phase-2 LLM swap).
- `agent/audit_log.py` — `InMemoryAuditSink` + `JSONLAuditSink`.
- `agent/tools/`:
  - `doc_search` — searches any retriever exposing `.search()`.
  - `sql` — read-only SQLite, parser-rejects writes.
  - `code_exec` — AST-validated, subprocess-sandboxed expression evaluator.
  - `report` — HTML report rendering.

### Added — API + dashboard

- `/v1/qa`, `/v1/citations/verify`, `/v1/agent`, `/v1/agent/tools`.
- Streamlit dashboard gained an **Agent** tab — quick-run buttons, trace
  expanders, per-call audit-log dataframe.

### Added — tooling + docs

- `make smoke` runs the full 8-stage pipeline (chunk → BM25 → eval → extract
  → eval → citation-verify → agent → audit-log).
- 9 test modules · **52 fast tests + 3 slow** · all passing.
- `docs/results/phase1.md` — measured Phase-1 baseline numbers.
- `CITATION.cff` and this CHANGELOG.

### Added — extraction

- `extraction/presets.py` — 8 hand-curated, schema-labeled financial passages.

### Fixed

- `code_exec` sandbox now permits `float`, `int`, `bool`, `str`, `bytes`,
  `frozenset`, `reversed`. Previously rejected `float(...)` casts.
- `pytest.ini_options.markers` registers `slow` so the warning is gone.

---

## [0.0.0] — 2026-04-28 — Scaffold

Initial repo skeleton: ingestion + chunker + BM25 + mock-LLM extraction +
4-metric eval + FastAPI + Streamlit + CI workflow.
