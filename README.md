<div align="center">

# finops-agent

### SEC-filing research agent: hybrid retrieval, schema-validated extraction, and a bounded ReAct agent over four audited tools

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Phases 1–6 wired](https://img.shields.io/badge/status-phases%201–6%20wired-success)](BUILD_PLAN.md)
[![CI](https://github.com/sandroama/finops-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/sandroama/finops-agent/actions/workflows/ci.yml)

[**Eval report**](docs/EVALUATION_REPORT.md) · [**Build plan**](BUILD_PLAN.md) · [**Research questions**](docs/research_questions.md) · [**Architecture**](docs/architecture.md) · [**Usage**](docs/USAGE.md) · [**API**](docs/API.md) · [**Deployment notes**](DEPLOYMENT.md)

</div>

---

## Summary

finops-agent is a research workbench for SEC filings. It chunks 10-K and 10-Q text, retrieves passages with BM25 and a dense
FAISS index fused by reciprocal rank fusion, extracts structured signals as JSON that is validated against a schema and
retried when invalid, and runs a bounded ReAct loop over four audited tools: document search, read-only SQL, a calculator,
and a report renderer, all behind a FastAPI service. The agent loop currently runs with scripted and heuristic backends,
and the extraction pipeline defaults to a deterministic mock LLM, so no LLM-generated answer has been evaluated and there
is no financial QA quality number. The repo also holds experiment modules for LoRA, DPO, quantization, and distillation.
Those ran only on small models or synthetic data (the LoRA and DPO training loops are protocol checks on CPU), so they
are not presented as results.

## What was measured, and what was not

| Area | Status | Notes |
|---|---|---|
| **Tool security** | Hardened in a later private version, **not yet in this public copy** | Red-teaming with a separate harness (AgentGauntlet) led to an AST sandbox for the calculator and SQLite's authorizer for read-only SQL. Those July 2026 fixes have not been synced here yet; until they are, do not expose the calculator or SQL tool in this copy to untrusted input. |
| **Retrieval, extraction, agent loop** | Working, offline | Runs end to end on the deterministic `MockLLMBackend` and the scripted/heuristic agent backends. OpenAI and Anthropic backends exist for extraction but no evaluated run is reported. |
| **Inference and vector-index quantization (RQ3, RQ4)** | Small-model experiments only | Run on CPU with `all-MiniLM-L6-v2` and a 320-vector BGE-small index queried 16 times. The reported size figures are byte-count calculations, not measured serving memory, and the 16-query sample is too small to support a retrieval-quality claim. |
| **Quality-per-dollar table (RQ5)** | Aggregator built | Collects the per-phase result files into one table. It holds small-model and placeholder rows, so it does not give a cost-per-answer figure. |
| **LoRA fine-tune (RQ1), citation DPO (RQ2), distillation** | Protocol only | The training loops run end to end on CPU with toy models and synthetic data. No quality result exists; a GPU run is described in [NEXT_STEPS.md](NEXT_STEPS.md). |

Details and the raw result files are in [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md) and [`docs/results/`](docs/results/).
Some of those files predate this summary and still print headline ratios from the small-model runs; read them with the limits above.

---

## Quickstart (30 seconds)

```bash
git clone https://github.com/sandroama/finops-agent.git && cd finops-agent

# 1. Install (Python 3.11+)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"

# 2. Run the full suite + the end-to-end smoke (no GPU, no API keys)
make test       # pytest tests/ — 104 tests (98 fast + 6 slow); `make test-fast` runs the fast subset in ~6s
make smoke      # ingest → chunk → BM25 → extract (mock) → eval

# 3. Optional: live API + demo UI
make api        # FastAPI → http://localhost:8000/docs
make ui         # Streamlit 5-tab demo → http://localhost:8501
```

The **entire pipeline runs offline** via the deterministic `MockLLMBackend` (schema-valid fake responses). Swap in `OpenAIBackend` / `AnthropicBackend` through `configs/base.yaml` when you want real generations. Reproduce every benchmark number with the commands in [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md).

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion"]
        SEC["SEC EDGAR<br/>10-K / 10-Q / 8-K"] --> CH["Chunker<br/>token-bounded + overlap"]
    end

    CH --> IDX[("Vector Index<br/>FAISS / Qdrant<br/>IVF-PQ — RQ4")]

    subgraph Retr["Retrieval"]
        BM25["BM25"] --> RRF["Hybrid<br/>Recip. Rank Fusion"]
        DENSE["Dense<br/>BGE-small"] --> RRF
        RRF --> RR["Cross-encoder<br/>reranker"]
    end
    IDX --> DENSE

    Q(["User question"]) --> API["FastAPI<br/>/v1/extract · /v1/qa<br/>/v1/citations/verify · /v1/agent"]
    API --> AGENT["Agent orchestrator<br/>bounded ReAct loop"]
    AGENT -->|tools| TOOLS["doc_search · sql<br/>code_exec · report"]
    TOOLS --> Retr
    AGENT --> EXTRACT["Structured extraction<br/>JSON + retry-on-invalid"]
    EXTRACT --> VERIFY["Citation faithfulness<br/>claim-split + verify"]
    VERIFY --> OUT(["Cited answer<br/>+ extracted signals"])

    subgraph Opt["Optimization experiments (small-model / protocol only)"]
        direction TB
        L["LoRA fine-tune<br/>RQ1"] --> D["Citation DPO<br/>RQ2"]
        D --> QN["Inference quant<br/>int8 — RQ3"]
        QN --> VQ["Vector-index quant<br/>RQ4"]
        VQ --> KD["Distillation<br/>small student"]
        KD --> PAR["Quality-per-$<br/>Pareto — RQ5"]
    end
    Opt -. improves .-> EXTRACT
    Opt -. improves .-> Retr
```

Deeper ASCII layer diagram: [`docs/architecture.md`](docs/architecture.md).

---

## See it run

```
┌─────────────────────────────────────────────────────────────┐
│  🟢 finops-agent — Phase 1 demo                              │
│  ─────────────────────────────────────────────────           │
│  Source text:                                                │
│  > "Apple Inc. lowered its gross margin guidance for Q4..." │
│                                                              │
│  Pipeline                                                    │
│    📦 chunked: 1 chunk                                       │
│    🔎 BM25 top-3: AAPL_chunk_00000 (score=2.41)              │
│    🤖 mock backend: 1 retry · ✅ valid JSON 1st try          │
│                                                              │
│  Extracted signals                                           │
│   ┌─────────┬───────────────────┬───────────┬────────────┐  │
│   │ Ticker  │ Event             │ Sentiment │ Confidence │  │
│   ├─────────┼───────────────────┼───────────┼────────────┤  │
│   │ AAPL    │ margin_pressure   │ negative  │ 0.55       │  │
│   └─────────┴───────────────────┴───────────┴────────────┘  │
│                                                              │
│   Evidence: "lowered its gross margin guidance for Q4 due   │
│              to higher input costs"                          │
└─────────────────────────────────────────────────────────────┘
```

**Deploy it free** to Hugging Face Spaces or Streamlit Cloud — see [DEPLOYMENT.md](DEPLOYMENT.md).

---

## Research questions

The project is organized around five research questions about making a domain agent better and cheaper. Only small-model or protocol runs exist so far.

| RQ | Question | Phase | Status |
|---|---|---|---|
| **RQ1** | Does LoRA fine-tuning improve structured financial signal extraction? | Phase 2 | wired (CPU protocol check · GPU run pending) |
| **RQ2** | Does citation-faithfulness DPO reduce unsupported claims? | Phase 3 | wired (CPU protocol check · GPU run pending) |
| **RQ3** | Quality vs. cost frontier under inference quantization (FP16 / 8-bit / 4-bit / KV-cache quant) | Phase 4 | small-model CPU run only |
| **RQ4** | Can vector-index quantization (PQ / OPQ / TurboQuant-inspired) preserve recall at lower memory? | Phase 5 | small-model CPU run only (n = 16 queries) |
| **RQ5** | What's the best **quality-per-dollar** configuration overall? | Phase 6 | aggregator built; no real cost data |

Full RQ definitions with pass criteria: [docs/research_questions.md](docs/research_questions.md). Build order: [BUILD_PLAN.md](BUILD_PLAN.md).

---

## Results discussion

The experiment tables and reproduction commands are in [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md). How to read them:

- **RQ3, int8 dynamic quantization** ([phase4.md](docs/results/phase4.md)): `quantize_dynamic` on `all-MiniLM-L6-v2`, a 22M-parameter encoder, on CPU. The size change is computed from parameter byte counts rather than measured in a running server, and output agreement is checked with one fingerprint cosine over a few prompts. Latency did not change at this scale. Nothing here says how int8 would behave on a 7B-class generator.
- **RQ4, vector-index quantization** ([phase5.md](docs/results/phase5.md)): five FAISS variants (flat, scalar-quantized, IVF-PQ) on a 320-vector BGE-small index with 16 queries. The compression figures come from the bytes-per-vector formula, and 16 queries cannot establish that recall is preserved.
- **RQ5, quality-per-dollar table** ([phase6_pareto.md](docs/results/phase6_pareto.md)): the aggregator reads every per-phase JSON in `docs/results/` and marks frontier configurations within each phase, since quality metrics differ across phases. Placeholder rows are marked n/a, and new result files drop in without code changes.

The CPU runs for RQ1 and RQ2 ([phase2.md](docs/results/phase2.md), [phase3.md](docs/results/phase3.md)) and the tiny-gpt2 distillation pair show that the LoRA, DPO, and distillation loops run end to end on toy models and a small synthetic preference set. They are protocol checks, not quality results; [NEXT_STEPS.md](NEXT_STEPS.md) has the GPU plan.

---

## What works today (Phase 1 — complete)

| Module | Status | What it does |
|---|---|---|
| `ingestion/sec_loader.py` | ✅ working | Pulls 10-K / 10-Q from EDGAR |
| `ingestion/chunker.py` | ✅ working | Token-bounded semantic chunker with overlap |
| `retrieval/bm25_baseline.py` | ✅ working | Lexical baseline; deterministic, no model |
| `retrieval/dense.py` | ✅ working | sentence-transformer dense retriever (BGE-small by default) |
| `retrieval/hybrid.py` | ✅ working | BM25 + dense fused via Reciprocal Rank Fusion |
| `retrieval/reranker.py` | ✅ working | BGE cross-encoder reranker for top-N rescoring |
| `extraction/llm_backend.py` | ✅ working | Mock + OpenAI + Anthropic backends behind one interface |
| `extraction/extract_signals.py` | ✅ working | Structured JSON extraction with retry-on-invalid |
| `extraction/presets.py` | ✅ working | 8 hand-curated, schema-labeled financial passages |
| `evaluation/extraction_eval.py` | ✅ working | JSON validity / per-field F1 / hallucination rate |
| `evaluation/citation_faithfulness.py` | ✅ working | Phase-1 heuristic: claim split + token-overlap verify |
| `evaluation/retrieval_eval.py` | ✅ working | recall@k / MRR / hit@k for any retriever |
| `agent/orchestrator.py` | ✅ working | Bounded ReAct loop; scripted + heuristic + (Phase 2+) LLM backends |
| `agent/audit_log.py` | ✅ working | Append-only sink; in-memory + JSONL backends |
| `agent/tools/doc_search_tool.py` | ✅ working | Searches the indexed corpus via any retriever |
| `agent/tools/sql_tool.py` | ✅ working | SQLite with seeded `filings` + `tickets` tables; read-only enforcement here predates the authorizer fix (see Summary) |
| `agent/tools/code_exec_tool.py` | ✅ working | AST-checked expression evaluator in a subprocess; predates the sandbox fix (see Summary) |
| `agent/tools/report_tool.py` | ✅ working | Stakeholder-ready HTML report rendering |
| `api/main.py` | ✅ working | `/v1/extract`, `/v1/qa`, `/v1/citations/verify`, `/v1/agent`, `/v1/agent/tools` |
| `dashboard/app.py` | ✅ working | 5-tab Streamlit: Pipeline · Agent · Ablations · Pareto · About |
| `llm_optimization/torch_quant_bench.py` | ✅ runs | Phase 4 — RQ3 int8 dynamic quant, small model on CPU |
| `llm_optimization/vector_quantization_bench.py` | ✅ runs | Phase 5 — RQ4 FAISS IVF-PQ / ScalarQuantizer, 320-vector index |
| `llm_optimization/quality_per_dollar.py` | ✅ runs | Phase 6 — RQ5 Pareto aggregator |
| `tests/` | ✅ **104 collected** | 19 test modules · 98 fast passing + 6 slow · fast subset ~6s; slow tests download models / run native quant |
| `llm_optimization/lora_finetune.py` | ✅ wired · GPU pending | Phase 2 — RQ1 (CPU smoke proven) |
| `llm_optimization/dpo_citation_alignment.py` | ✅ wired · GPU pending | Phase 3 — RQ2 (CPU smoke proven) |
| `llm_optimization/distillation/` | ✅ wired · GPU pending | Phase 6 — RQ5 student KD |

Run `make smoke` to verify Phase 1 end-to-end. Run `make test` to run the full suite. The CI workflow runs the fast subset on Python 3.11 and 3.12.

---

## Repository layout

```
finops-agent/
├── README.md                # this file
├── BUILD_PLAN.md            # phase-by-phase milestones
├── NEXT_STEPS.md            # GPU unblock plan for RQ1/RQ2
├── LICENSE                  # MIT
├── Makefile                 # make install / test / smoke / api / ui
├── pyproject.toml           # deps with extras: dev, quant, vllm, ui
├── configs/base.yaml        # Hydra config
├── data/                    # gitignored
├── notebooks/               # exploration
├── tests/                   # pytest (19 modules)
├── scripts/                 # CLI entrypoints
├── docs/
│   ├── architecture.md      # ASCII layered diagram
│   ├── research_questions.md# 5 RQs with pass criteria
│   ├── EVALUATION_REPORT.md # consolidated results
│   └── results/             # one md + json per phase deliverable
├── dashboard/app.py         # Streamlit demo
├── hf_space/app.py          # Hugging Face Spaces entrypoint
├── .github/workflows/ci.yml # tests on push
└── src/finops/
    ├── ingestion/           # SEC, transcripts, news, ops docs
    ├── retrieval/           # BM25 + dense + hybrid + reranker
    ├── extraction/          # structured signal extraction
    ├── agent/               # tool-using agent
    ├── llm_optimization/    # ★ LoRA, DPO, quantization, distillation
    ├── evaluation/          # extraction F1, retrieval, citation, alpha backtest
    └── api/                 # FastAPI service
```

---

## What this project is NOT

- ❌ A TurboQuant kernel reproduction. The intellectual contribution is honest *benchmarking* across configurations (TurboQuant-inspired), not new CUDA kernels.
- ❌ A finished financial QA system. No LLM-generated answer has been evaluated, and there is no QA accuracy or cost-per-answer number.
- ❌ Pretraining from scratch. "Make the LLM better" = LoRA + DPO + distillation + quantization. Not pretraining.

---

## Datasets

All public + free + reproducible:

- **SEC EDGAR** — 10-K / 10-Q / 8-K (via `sec-edgar-downloader` or direct EDGAR pulls)
- **Earnings transcripts** — Seeking Alpha public excerpts; or `huggingface/financial_phrasebank`
- **FinQA / TAT-DQA / TAT-QA / ConvFinQA** — numerical-reasoning evaluation;
  these datasets do not directly provide the event/sentiment schema required
  by RQ1. Real extraction labels use the leakage-audited JSONL contract in
  `finops.data.training_records` and must record their provenance.
- **CFPB Consumer Complaints** — for the JPMC framing variant
- **Banking77** — small intent classification
- **NIAH + Sequential-NIAH** — long-context eval

---

## License & credits

MIT (this repo). Datasets retain their own licenses.

Built with: PyTorch, Hugging Face Transformers, PEFT, sentence-transformers, Qdrant / FAISS, vLLM, FastAPI, MLflow, Weights & Biases, Streamlit.

**Third-party licenses:** all dependencies are pulled via pip and keep their own (Apache/MIT/BSD) licenses; model weights follow their Hugging Face model cards; SEC EDGAR filings are public-domain US government data.

References:
- [TurboQuant — Google Research, 2024](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/) — KV-cache + vector quantization
- [GraphRAG — Microsoft Research, 2024](https://www.microsoft.com/en-us/research/project/graphrag/) — graph-aware retrieval (companion project)
- [DPO — Rafailov et al., 2023](https://arxiv.org/abs/2305.18290) — preference alignment
- [LoRA — Hu et al., 2021](https://arxiv.org/abs/2106.09685) — parameter-efficient fine-tuning
