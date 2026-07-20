# API Reference — finops-agent

The OpenAPI 3.1 spec is canonically at [`openapi.json`](openapi.json) and live at `http://localhost:8000/openapi.json` while the server is running. Swagger UI: `http://localhost:8000/docs`. This page is the human-readable companion.

**Base URL**: `http://localhost:8000` (dev) · TLS-terminated reverse proxy in production.
**Auth**: none in dev; production deploys should sit behind an API gateway.
**Content type**: `application/json` for all `POST` bodies and responses.

---

## `GET /health` · meta

Liveness/readiness probe. Returns the running version and the LLM backend selected at process start.

**Response 200** — `HealthResponse`
```json
{
  "status": "ok",
  "version": "0.1.0",
  "backend": "mock"
}
```

---

## `POST /v1/extract` · extraction

Extract structured financial signals from a passage of free text. Wraps `finops.extraction.extract()`; retries with corrective re-prompting up to 2 times on invalid JSON.

**Request** — `ExtractRequest`
| Field | Type | Required | Notes |
|---|---|---|---|
| `text` | string | ✓ | The passage to extract from. `min_length=1`. |
| `source_id` | string | — | Identifier carried through to the audit log. Default `"ad-hoc"`. |

**Response 200** — `ExtractResponse`
| Field | Type | Notes |
|---|---|---|
| `output` | `ExtractionOutput` | Pydantic-typed signals (revenue, segments, guidance…). |
| `backend` | string | Which LLM was actually used (`mock` / `openai` / `anthropic`). |
| `model` | string | Specific model id (e.g. `gpt-4o-mini`). |
| `json_valid_first_try` | bool | Whether the LLM emitted parseable JSON on attempt #1. |
| `retries` | int | Number of corrective retries triggered. |

---

## `POST /v1/qa` · qa

Citation-grounded question answering. BM25 retrieves the top-k passages over the loaded corpus, then the LLM answers grounded in those passages.

**Request** — `QARequest`
| Field | Type | Required | Notes |
|---|---|---|---|
| `question` | string | ✓ | Natural-language question. `min_length=1`. |
| `top_k` | int | — | Retrieval pool size. Default `5`. |

**Response 200**
```json
{
  "answer": "iPhone revenue was $69.7B in Q1 2024.",
  "passages": [
    {"chunk_id": "AAPL_10Q_2024Q1#3", "score": 12.4, "text": "…"}
  ],
  "backend": "mock",
  "model": "mock-stub-v1"
}
```

---

## `POST /v1/citations/verify` · eval

Heuristic content-token-overlap verifier. Returns whether the `answer` is supported by the `evidence` passage above the configured threshold.

**Request** — `CitationFaithfulnessRequest`
| Field | Type | Required | Notes |
|---|---|---|---|
| `answer` | string | ✓ | The claim to verify. |
| `evidence` | string | ✓ | The supporting passage. |
| `threshold` | float | — | Default `0.5`, range `[0.0, 1.0]`. |

**Response 200**
```json
{"supported": true, "score": 0.71, "threshold": 0.5}
```

The Phase-5 evaluation in `graphrag-citations` shows DeBERTa-MNLI agrees with this heuristic within 2pp at 22,000× the latency cost — see `docs/EVALUATION_REPORT.md` § Verifier comparison.

---

## `POST /v1/agent` · agent

Multi-step ReAct loop with a fixed tool roster. The orchestrator emits one tool call per step, validates the tool's JSON-schema, executes, and feeds the result back into the next step. All steps are appended to an audit log.

**Request** — `AgentRequest`
| Field | Type | Required | Notes |
|---|---|---|---|
| `question` | string | ✓ | The user's question. |
| `max_steps` | int | — | Step ceiling. Default `4`, range `[1, 8]`. |

**Response 200** — `AgentResponse`
| Field | Type | Notes |
|---|---|---|
| `trace` | object | Final answer + per-step reasoning + tool inputs/outputs. |
| `audit` | array | One record per step: `{step, kind, tool_name, tool_args, tool_result, error}`. |

---

## `GET /v1/agent/tools` · agent

Returns each registered tool's JSON-schema manifest. Useful for client-side validation before calling `/v1/agent`, or for plumbing the tools into a different orchestrator.

**Response 200**
Tool names match the orchestrator's dispatch keys (`doc_search`, `sql`, `code_exec`, `report`). Descriptions below are the verbatim `description` fields from each tool's `manifest()`:

```json
[
  {
    "name": "doc_search",
    "description": "Search the indexed financial corpus for relevant passages.",
    "input_schema": { "...": "JSON-schema" }
  },
  {"name": "sql",       "description": "Run a read-only SQL query against the operational filings database.", "input_schema": {}},
  {"name": "code_exec", "description": "Evaluate a small numerical/arithmetic Python expression with numpy + pandas. No imports, no statements, no I/O.", "input_schema": {}},
  {"name": "report",    "description": "Render a stakeholder-ready HTML report from structured findings.", "input_schema": {}}
]
```

---

## Error model

All errors return RFC-7807-style payloads:

```json
{"detail": "extraction failed: invalid JSON after 2 retries"}
```

Common HTTP statuses:
- `200` — success
- `422` — Pydantic validation failure (malformed request body)
- `500` — internal error (unhandled exception in the pipeline; logs include traceback)

---

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `FINOPS_BACKEND` | `mock` | LLM backend: `mock` / `openai` / `anthropic`. |
| `OPENAI_API_KEY` | — | Required when `FINOPS_BACKEND=openai`. |
| `ANTHROPIC_API_KEY` | — | Required when `FINOPS_BACKEND=anthropic`. |
| `FINOPS_LOG_LEVEL` | `INFO` | Loguru level. |

---

## Regenerating this file

```bash
python -c "import json; from finops.api.main import app; print(json.dumps(app.openapi(), indent=2))" > openapi.json
```
