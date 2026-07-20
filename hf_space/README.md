---
title: finops-agent
emoji: 🟢
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: "1.39.0"
app_file: app.py
pinned: true
license: mit
short_description: Efficient FinOps Intelligence Agent — RAG + LoRA + DPO + quantization.
tags:
  - finance
  - llm
  - rag
  - quantization
  - distillation
---

# finops-agent on Hugging Face Spaces

This Space hosts the live demo of [finops-agent](https://github.com/sandroama/finops-agent).

It runs the full Phase 1 pipeline:

1. Paste a financial passage
2. Pipeline chunks → BM25 retrieves → mock LLM extracts structured signals
3. Inspect per-chunk extracted signals + JSON-validity diagnostic

Mock backend by default (no API keys needed). To use OpenAI / Anthropic, add
`OPENAI_API_KEY` or `ANTHROPIC_API_KEY` as Space secrets.

## Measured headline results (CPU, reproducible)

- **47.5% model-memory cut** from torch dynamic int8 on `all-MiniLM-L6-v2`
  (90.8 MB → 47.7 MB, exact byte ratio) at **0.989** hidden-state overlap — a
  single fingerprint cosine (8 calls, 3 prompts), a sanity proxy, not a
  downstream-quality claim.
- **192× vector-index compression** (FAISS IVF-PQ m=8 vs flat fp32) at
  **recall@10 parity** — all 5 variants return identical per-query hits;
  absolute recall is 0.375 on n = 16 queries (Wilson 95% CI [0.185, 0.614]).
- **Distillation smoke:** tiny-gpt2 student reaches quality 0.9976 vs. its
  teacher (final_loss = 0.0024) — protocol-proof only; real KD numbers await a
  GPU run.

Sources and methodology: [docs/EVALUATION_REPORT.md](https://github.com/sandroama/finops-agent/blob/main/docs/EVALUATION_REPORT.md) (see "Statistical rigor & limitations").

See [the project README](https://github.com/sandroama/finops-agent) for the full RQ list and architecture.
