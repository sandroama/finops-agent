# Usage — finops-agent

Practical cookbook. For *what is this* see [`README.md`](../README.md); for *how is it built* see [`architecture.md`](architecture.md); for *what was measured* see [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md).

## Setup (one-time)

```bash
git clone https://github.com/sandroama/finops-agent.git && cd finops-agent
python3.12 -m venv .venv && source .venv/bin/activate
make install-dev          # runtime + dev (pytest, ruff, mypy)
make install-quant        # add Phase 4 quantization extras (optional)
```

Defaults to a **mock LLM backend** so you can run everything offline. To use a real backend, set one of:

```bash
export FINOPS_BACKEND=openai     ANTHROPIC_API_KEY=…   # or
export FINOPS_BACKEND=anthropic  OPENAI_API_KEY=…
```

## Common workflows

### 1. Run the smoke test (≤60s, CPU only)

```bash
make smoke
```

End-to-end: SEC ingestion → token-bounded chunking → BM25 retrieval → mock-LLM extraction → JSON-validity / per-field F1 / hallucination-rate eval. Prints a summary; exits non-zero on regressions.

### 2. Live demo

```bash
make api      # FastAPI on http://localhost:8000   /docs for Swagger UI
make ui       # Streamlit on http://localhost:8501  (Try-it-out tabs)
```

The dashboard has 5 tabs: **Live demo · vs. baseline · Evaluation · Methodology · About**. The "vs. baseline" tab toggles backend (mock / openai / anthropic) and replays the same prompt through each.

### 3. Extract structured signals from a passage

```bash
curl -X POST http://localhost:8000/v1/extract \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Apple reported Q1 revenue of $123.9B, up 2.0% YoY, with iPhone revenue of $69.7B.",
    "source_id": "AAPL_10Q_2024Q1"
  }'
```

Returns an `ExtractResponse` with the structured `output`, plus `json_valid_first_try` (whether the LLM emitted clean JSON on attempt 1) and `retries` (how many invalid-JSON retries kicked in).

### 4. Citation-grounded QA

```bash
curl -X POST http://localhost:8000/v1/qa \
  -H "Content-Type: application/json" \
  -d '{"question": "What was iPhone revenue in Q1 2024?", "top_k": 5}'
```

Returns the answer plus the supporting passages (BM25-retrieved) used to ground it.

### 5. Verify a citation against evidence

```bash
curl -X POST http://localhost:8000/v1/citations/verify \
  -H "Content-Type: application/json" \
  -d '{
    "answer": "iPhone revenue was $69.7B in Q1 2024.",
    "evidence": "Apple reported iPhone revenue of $69.7B for the quarter ending December 30, 2023.",
    "threshold": 0.5
  }'
```

Returns `{supported: bool, score: float, threshold: float}`. Threshold is the minimum content-token-overlap fraction needed for `supported=true`.

### 6. Run the agent (multi-step ReAct loop)

```bash
curl -X POST http://localhost:8000/v1/agent \
  -H "Content-Type: application/json" \
  -d '{"question": "Compare iPhone vs Mac revenue last quarter and produce a one-paragraph report.", "max_steps": 4}'
```

Tools available: `sql_tool` (SQLite over a small earnings table), `doc_search` (BM25 over the SEC corpus), `code_exec` (sandboxed Python with `float`/`int`/`bool`/`abs`/`min`/`max`/`round`/`sum` builtins), `report` (final synthesis). The audit trail is in the response under `audit[]`.

### 7. Reproduce a phase

```bash
# Phase 4 — torch dynamic int8 vs fp32 (latency/memory/quality)
python scripts/run_torch_quant_bench.py
# writes docs/results/phase4_torch_quant.{json,md}

# Phase 5 — FAISS flat / scalar-int8 / IVF-PQ comparison
python scripts/run_vector_quant_bench.py

# Phase 6 — auto-aggregate the quality-per-dollar Pareto from phase-4/5 JSONs
python scripts/run_quality_per_dollar.py
```

## Tips

- **Mock backend is fast and deterministic** — perfect for CI and demos. Real backends are only needed for accuracy benchmarks against external eval suites.
- **`json_valid_first_try`** in extraction responses tracks how often the model emits clean JSON without retry; it's the cheapest single signal of prompt/format quality.
- **The Streamlit dashboard re-uses the FastAPI service** — they share the same `extract()` and `qa()` core, so anything you can do in the UI you can do over HTTP.
- **Phase JSONs are versioned**. Re-running a phase script overwrites `docs/results/phase{N}_*.json`. To preserve a baseline, copy it before re-running.
