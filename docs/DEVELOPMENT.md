# Development — finops-agent

Targeted at: future-me coming back after a month, or a contributor reading the repo cold.

## Repository layout

```
finops-agent/
├── src/finops/
│   ├── ingestion/           # SEC loader · token-bounded chunker
│   ├── retrieval/           # BM25 baseline · dense · hybrid · reranker
│   ├── extraction/          # structured-extraction prompts + retries
│   ├── llm_optimization/    # LoRA · DPO · torch-quant · vector-quant · quality/$
│   ├── agent/               # ReAct orchestrator · audit log · tools/
│   ├── api/                 # FastAPI service (main.py)
│   ├── evaluation/          # extraction · retrieval · citation_faithfulness
│   └── llm_backends/        # mock · openai · anthropic
├── dashboard/app.py         # Streamlit demo (5 tabs)
├── scripts/                 # smoke + per-phase benchmark runners
├── tests/                   # pytest (19 modules · 98 fast + 6 slow)
├── configs/                 # Hydra YAMLs
└── docs/                    # this folder
```

The boundary between modules is enforced by import direction:
**ingestion → retrieval → extraction → agent → api**, with `evaluation` and `llm_optimization` consumed only by scripts and tests (never by the API).

## Running tests

```bash
make test                     # full suite (incl. slow markers, ~30s)
make test-fast                # fast-only (pytest -m "not slow", ~6s)
pytest tests/test_extraction.py::test_invalid_json_retry -v   # one
```

Markers in use:
- `slow` — tests that load real models or large corpora; default-deselected by `make test-all` at portfolio level.
- `requires_openai` / `requires_anthropic` — hit real APIs; skipped unless the key env var is set.

## Adding a new tool to the agent

1. Subclass `finops.agent.tools.base.Tool` (see `sql_tool.py` for a tiny reference).
2. Define `name`, `description`, `input_schema` (JSON-schema dict), and `_run(args: dict) -> dict`.
3. Register it in `finops.agent.orchestrator.Orchestrator.__init__`'s `_tools` dict.
4. Add a unit test under `tests/agent/test_<tool_name>.py` that exercises `manifest()` and `_run()` separately.
5. The new tool surfaces automatically at `GET /v1/agent/tools` and becomes callable from `/v1/agent`.

The orchestrator handles JSON-schema validation, error capture, and audit-log writes — the tool just needs to be a pure function `dict → dict`.

## Adding a new LLM backend

1. Add a class to `finops.llm_backends.<name>` implementing `BaseBackend.complete(prompt, system, max_tokens, temperature) -> str`.
2. Wire it into `finops.llm_backends.factory.get_backend()`.
3. Set `FINOPS_BACKEND=<name>` to use it; the API picks it up at process start.
4. Add an integration test marked `@pytest.mark.requires_<name>` so CI doesn't try to hit the live API.

## Common debug paths

| Symptom | Likely cause | Fix |
|---|---|---|
| `make smoke` hangs at extraction | A real backend is set but key is missing | `unset FINOPS_BACKEND` to fall back to mock |
| `pytest` reports `requires_openai` skipped | Expected — these are gated tests | Set `OPENAI_API_KEY` to run them |
| `make ui` 404s on `/health` | API server not running on `:8000` | Start `make api` in a second terminal |
| FAISS index empty on first query | `phase5_vector_quant.json` not yet generated | `python scripts/run_vector_quant_bench.py` |
| `quality_per_dollar` complains about missing inputs | Phase-4/5 JSONs absent | Re-run those phase scripts first |
| Streamlit re-renders forever on tab switch | Cached extractor state stale | Restart `make ui` (clears `@st.cache_resource`) |

## Adding / regenerating measurements

Per-phase scripts live in `scripts/run_*.py`. Each writes a `docs/results/phase{N}_*.json` artifact and a sibling `.md` summary.

To add a new measurement, write `scripts/run_<topic>.py` that emits `docs/results/<topic>.json` (list of dicts) plus a sibling `.md` summary.

## Coding standards

- **Format**: `make format` (ruff format).
- **Lint**: `make lint` (ruff check + mypy strict on `src/`).
- **Type-hints required** on every public function in `src/finops/`. Tests can be loosely typed.
- **Logs**: use `loguru.logger`; do not `print()` from library code.
- **Configs**: prefer `configs/*.yaml` + Pydantic over scattered constants.

## CI

`.github/workflows/ci.yml` runs:
1. `pip install -e ".[dev]"`
2. `make lint` · `make typecheck`
3. `pytest tests/ -m "not slow"`
4. `python scripts/run_extraction_smoke.py` (smoke check)

The `slow` and `requires_*` tests run on a separate weekly cron only.

## Where to look first when debugging a regression

1. `tests/` — does any test reproduce the failure?
2. `docs/results/` — did the headline number change vs. the last commit?
3. `audit_log` (in-memory or `runs/audit.jsonl`) — for agent issues, the per-step trace is the fastest way to see where reasoning broke.
4. `dashboard/app.py` — the UI shows the same output the API returns; if the dashboard works but the API client doesn't, it's a client-side bug.
