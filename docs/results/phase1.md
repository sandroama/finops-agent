# Phase 1 results — measured

> Captured **2026-04-28** from `python scripts/run_extraction_smoke.py` on the
> 3-passage synthetic eval set with the deterministic `MockLLMBackend` and the
> `HeuristicAgentBackend`. Reproducible from `make smoke`.

---

## Test environment

| Component | Value |
|---|---|
| Python | 3.12.13 |
| Platform | macOS (Darwin 25.4.0, arm64) |
| Backend | `MockLLMBackend` (deterministic, offline) |
| Agent backend | `HeuristicAgentBackend` (rule-based router) |
| Eval set | 3 hand-labeled financial passages (AAPL margin / MSFT guidance / NVDA supply) |

---

## Retrieval — BM25 baseline

| Metric | Value |
|---|---|
| Examples | 3 |
| Recall@3 | 1.000 |
| MRR | 1.000 |
| Hit@3 | 1.000 |

> The eval set is small and lexically clean — every gold chunk shares ≥1 keyword
> with its query, so BM25 is saturated. Phase 2 expands the eval set to FinQA's
> dev split, which is harder.

---

## Extraction — `MockLLMBackend` baseline

| Metric | Value |
|---|---|
| Examples | 3 |
| JSON validity rate | 100% |
| Event-type macro-F1 | 1.000 |
| Sentiment macro-F1 | 1.000 |
| Ticker accuracy | 0.000 |
| Hallucination rate | 0.333 |

### Honest interpretation

* **F1 = 1.0 is *not* impressive** — the mock backend's keyword rules are
  hand-aligned to the test labels. This is the floor every Phase-2+ improvement
  must clear, not a signal of quality.
* **Ticker accuracy = 0** — the mock's regex is too greedy on multi-token
  tickers ("Inc.", "Corp.") and gets `None`. This is a known failure mode the
  LoRA-fine-tuned model in RQ1 is supposed to fix.
* **Hallucination rate = 0.333** — one of three "evidence" strings the mock
  picked is a sentence boundary that doesn't appear *verbatim* in the source
  after whitespace normalization. This is a heuristic-vs-NLI gap that the
  Phase-5 verifier will close.

---

## Citation faithfulness — heuristic verifier

A synthesized 2-claim answer was checked against an evidence string containing
*only* the AAPL excerpt:

```
Answer:
  Apple lowered margin guidance for Q4 due to higher input costs.
  Microsoft acquired a cybersecurity vendor — but no acquisition appears here.
```

| Metric | Value |
|---|---|
| Claims | 2 |
| Supported | 1 |
| Claim support rate | 0.500 |
| Unsupported-claim rate | 0.500 |
| Citation precision | 0.500 |

The unsupported claim was correctly flagged — this is a deliberate-failure
test: the second claim's content (Microsoft + acquisition) is absent from the
cited evidence.

---

## Agent loop

| Metric | Value |
|---|---|
| Question | "How many filings are in scope?" |
| Backend | `HeuristicAgentBackend` |
| Steps | 2 |
| Halted reason | `final` |
| Tool calls | 1 (`sql`) |
| Tool latency | 0 ms (in-memory SQLite) |
| Audit rows | 1 |

The router chose `sql` correctly (the question contains "how many"). The agent
finalized in one round-trip after seeing the SQL result. The audit row records
the args, summary, success status, and timing.

---

## Reproducibility

All numbers above can be reproduced with:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/run_extraction_smoke.py
```

The mock backend is deterministic, so two runs in a row produce identical
metrics. The agent's `session_id` (a UUID) is the only non-deterministic field.

---

## What this Phase-1 baseline does *not* claim

* **No real model is fine-tuned yet.** RQ1 (LoRA) lands in Phase 2.
* **No real quantization is benchmarked yet.** RQ3 lands in Phase 4 — Phase 1
  measures pipeline correctness, not model quality.
* **No real claim decomposer.** Phase 1 splits on terminal punctuation — a
  Phase-5 LLM-based decomposer with NLI verification will replace this with no
  interface change.

The point of Phase 1 is to make every Phase-2+ improvement *measurable* — every
RQ has a ready-to-run baseline and an honest floor.
