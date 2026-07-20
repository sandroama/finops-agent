<div align="center">

# finops-agent

### Efficient financial LLM agent — RAG + LoRA + DPO + quantization + distillation for SEC-filing Q&A

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Phases 1–6 wired](https://img.shields.io/badge/status-phases%201–6%20wired-success)](BUILD_PLAN.md)
[![CI](https://github.com/sandroama/finops-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/sandroama/finops-agent/actions/workflows/ci.yml)
[![Eval Report](https://img.shields.io/badge/eval-RQ3–RQ5%20measured%20·%20RQ1–RQ2%20protocol--proof-success)](docs/EVALUATION_REPORT.md)
[![🤗 Demo](https://img.shields.io/badge/🤗-Spaces%20deployable-FF9D00)](DEPLOYMENT.md)

[**Live demo**](DEPLOYMENT.md) · [**Eval report**](docs/EVALUATION_REPORT.md) · [**Build plan**](BUILD_PLAN.md) · [**Research questions**](docs/research_questions.md) · [**Architecture**](docs/architecture.md) · [**Usage**](docs/USAGE.md) · [**API**](docs/API.md)

</div>

---

## Headline results

Every number below is **measured** and reproducible from the commands in [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md). Sources are linked.

| Result | Number | What it means | Source |
|---|---|---|---|
| **Inference quantization (RQ3)** | **47.5% memory cut** at **0.989** hidden-state overlap | torch dynamic int8 on `all-MiniLM-L6-v2` (90.8 MB → 47.7 MB) with near-identical outputs | [phase4.md](docs/results/phase4.md) |
| **Vector-index quantization (RQ4)** | **192× smaller index** at **recall@10 parity** | All 5 FAISS variants tie on per-query hits (abs. recall 0.375, n=16); IVF-PQ m=8 gives the 192× memory cut | [phase5.md](docs/results/phase5.md) |
| **Quality-per-dollar Pareto (RQ5)** | **9-config** table, per-phase frontiers auto-aggregated | One table across Phases 4–6; frontiers computed within each phase (quality metrics are incomparable across phases); protocol-proof placeholder rows marked n/a | [phase6_pareto.md](docs/results/phase6_pareto.md) |

*Further results pending GPU run — see [NEXT_STEPS.md](NEXT_STEPS.md).* The LoRA fine-tune (RQ1) and citation-faithfulness DPO (RQ2) training loops are protocol-proven end-to-end on CPU; their **quality** numbers (F1 lift, unsupported-claim-rate drop on a 7B-class base) need a real GPU run.

> **Statistical rigor (read before citing).** These are CPU-measured point
> estimates on small samples — honest floors, not tight benchmarks. Exact `n`,
> methodology, and 95% CIs are in
> [EVALUATION_REPORT → Statistical rigor & limitations](docs/EVALUATION_REPORT.md#statistical-rigor--limitations);
> regenerate them with `python scripts/compute_cis.py`.
>
> - **47.5% memory cut / 192× compression** — *exact byte ratios*, no sampling variance.
> - **0.989 hidden-state overlap** — a **single fingerprint cosine** (8 forward passes over 3 prompts), a sanity proxy, **not** a downstream-quality claim; no CI is claimed for one scalar.
> - **recall@10 parity across all 5 FAISS variants (not 100% absolute recall; abs = 0.375, n = 16)** — the defensible claim is the **parity** (all 5 FAISS variants return identical per-query hits), not the absolute recall: 0.375 on **n = 16** queries over a **320-vector** index, Wilson 95% CI **[0.185, 0.614]**. The wide band is the small-`n` reality; a ~200–500-query held-out set would tighten it ≈3.5–5.6×.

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

    subgraph Opt["★ Optimization layer (the differentiator)"]
        direction TB
        L["LoRA fine-tune<br/>RQ1"] --> D["Citation DPO<br/>RQ2"]
        D --> QN["Inference quant<br/>int8 — RQ3"]
        QN --> VQ["Vector quant<br/>192× — RQ4"]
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

## Why this project is different

Most "RAG over financial docs" projects stop at *"I used LangChain."* This one explicitly answers **5 falsifiable research questions** about how to make a domain LLM agent measurably better and cheaper.

| RQ | Question | Phase | Status |
|---|---|---|---|
| **RQ1** | Does LoRA fine-tuning improve structured financial signal extraction? | Phase 2 | wired (CPU smoke ✅ · GPU run pending) |
| **RQ2** | Does citation-faithfulness DPO reduce unsupported claims? | Phase 3 | wired (CPU smoke ✅ · GPU run pending) |
| **RQ3** | Quality vs. cost frontier under inference quantization (FP16 / 8-bit / 4-bit / KV-cache quant) | Phase 4 | **CPU floor measured ✅** |
| **RQ4** | Can vector-index quantization (PQ / OPQ / TurboQuant-inspired) preserve recall at lower memory? | Phase 5 | **measured ✅** |
| **RQ5** | What's the best **quality-per-dollar** configuration overall? | Phase 6 | **9-config Pareto ✅** |

Full RQ definitions with pass criteria: [docs/research_questions.md](docs/research_questions.md). Build order: [BUILD_PLAN.md](BUILD_PLAN.md).

---

## Results discussion

The full ablation tables, honest failure analysis, and reproduction commands live in [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md). Highlights:

- **RQ3 — int8 dynamic quantization** ([phase4.md](docs/results/phase4.md)): `quantize_dynamic` drops the Linear-layer weights of `all-MiniLM-L6-v2` from **90.8 MB to 47.7 MB (−47.5%)** while keeping a **0.989** cosine overlap on forward-pass hidden-state fingerprints. Latency is unchanged at this 22M-param scale — qnnpack's int8 matmul ties optimized fp32 BLAS on small matrices. NF4/GPTQ/AWQ and KV-cache quant are GPU-only and slot into the same harness.
- **RQ4 — vector-index quantization** ([phase5.md](docs/results/phase5.md)): on a 320-vector BGE-small corpus, **all five FAISS variants tie on recall@10**. IVF-PQ m=8 gives a **192× memory reduction** (1,536 → 8 bytes/vec) at the same retrieval quality. Extrapolated to 10⁷ docs: flat fp32 = 15 GiB vs. IVF-PQ m=8 = 80 MiB.
- **RQ5 — quality-per-dollar Pareto** ([phase6_pareto.md](docs/results/phase6_pareto.md)): the aggregator reads every per-phase JSON in `docs/results/` and auto-builds a **9-config** table, marking dominated vs. Pareto-frontier configurations **within each phase** (quality metrics are incomparable across phases, so no cross-phase domination) and flagging unmeasured protocol-proof rows (the tiny-gpt2 distillation pair) as n/a. Future GPU JSONs (e.g. `phase2_lora_real.json`) drop in with **zero code changes**.

The CPU smokes for RQ1/RQ2 ([phase2.md](docs/results/phase2.md), [phase3.md](docs/results/phase3.md)) prove the LoRA and DPO training loops run end-to-end (DPO reward-accuracy hits 1.000 in 2 epochs on a 12-pair synthetic set). The same goes for the **distillation** smoke: the tiny-gpt2 student reaches quality 0.9976 vs. its teacher (final_loss = 0.0024, [phase6_pareto.md](docs/results/phase6_pareto.md)) — a protocol-proof on a toy pair, not a compression-quality claim. They are deliberately **not** presented as quality claims — see [NEXT_STEPS.md](NEXT_STEPS.md) for the GPU plan that turns them into real F1 / faithfulness numbers.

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
| `agent/tools/sql_tool.py` | ✅ working | Read-only SQLite with seeded `filings` + `tickets` tables |
| `agent/tools/code_exec_tool.py` | ✅ working | AST-validated, subprocess-sandboxed expression evaluator |
| `agent/tools/report_tool.py` | ✅ working | Stakeholder-ready HTML report rendering |
| `api/main.py` | ✅ working | `/v1/extract`, `/v1/qa`, `/v1/citations/verify`, `/v1/agent`, `/v1/agent/tools` |
| `dashboard/app.py` | ✅ working | 5-tab Streamlit: Pipeline · Agent · Ablations · Pareto · About |
| `llm_optimization/torch_quant_bench.py` | ✅ **measured** | Phase 4 — RQ3 int8 dynamic quant (CPU floor) |
| `llm_optimization/vector_quantization_bench.py` | ✅ **measured** | Phase 5 — RQ4 FAISS IVF-PQ / ScalarQuantizer |
| `llm_optimization/quality_per_dollar.py` | ✅ **measured** | Phase 6 — RQ5 Pareto aggregator |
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
- ❌ A generic RAG demo. The 5 RQs and the ablation tables they produce differentiate this from "I used LangChain."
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
