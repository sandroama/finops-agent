# Architecture

```
                    ┌──────────────┐
   user query  ───► │   FastAPI    │ ◄──── /v1/extract  /v1/qa  /health
                    └──────┬───────┘
                           │
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
   ┌────────┐        ┌──────────┐       ┌───────────┐
   │ Agent  │        │Extraction│       │ Citation  │
   │ Orchg. │        │ pipeline │       │  QA + RAG │
   └───┬────┘        └────┬─────┘       └────┬──────┘
       │                  │                  │
       ├──► sql_tool      │                  │
       ├──► doc_search    ▼                  ▼
       ├──► code_exec  ┌─────────────────────────┐
       ├──► report     │ Retrieval Layer         │
       │               │ BM25 + Dense + Hybrid   │
       ▼               │ + Reranker              │
   audit_log           └──────────┬──────────────┘
   (Postgres)                     │
                                  ▼
                        ┌──────────────────┐
                        │ Vector Index     │  ◄── PQ / OPQ / TurboQuant variants (RQ4)
                        │ (Qdrant / FAISS) │
                        └──────────────────┘

                                  ▲
                                  │
                        ┌─────────┴──────────┐
                        │ Ingestion          │
                        │ SEC + transcripts  │
                        │ + news + ops docs  │
                        └────────────────────┘

                  ─── ★ A+ optimization layer ───

   ┌──────────────────────────────────────────────────────┐
   │ llm_optimization/                                    │
   │                                                      │
   │  baseline_eval (RQ baseline)                         │
   │       │                                              │
   │       ├── lora_finetune (RQ1) ─────► LoRA adapter ───┐
   │       │                                              │
   │       ├── dpo_citation_alignment (RQ2) ─► DPO model ─┤
   │       │                                              │
   │       ├── quantization_bench (RQ3) ─────► quant cfgs─┤
   │       │                                              │
   │       ├── kv_cache_bench (RQ3) ──────────► KV dtypes─┤
   │       │                                              │
   │       ├── vector_quantization_bench (RQ4)─► PQ idx ──┤
   │       │                                              │
   │       └── distillation/ ─────────────► 1.5B student ─┤
   │                                                      │
   │       quality_per_dollar.py (RQ5) ─► Pareto frontier─┘
   └──────────────────────────────────────────────────────┘
```

## Layered design

The system has 4 layers; each is independently testable and ablatable.

1. **Ingestion + Storage** — pulls raw text, normalizes, chunks, persists. Stable.
2. **Retrieval** — given a query, returns ranked chunks. Has FP32 baseline + quantized variants for RQ4.
3. **Generation** — given chunks + question, produces a citation-grounded answer. Has zero-shot baseline + LoRA + DPO variants for RQ1, RQ2.
4. **Optimization layer** — orthogonal to the layers above. Each module produces an ablation table. Quantization (RQ3, RQ4) and distillation (RQ5) are the headline contributions.

## Why this layout

- **Modular.** You can swap retrieval (BM25 ↔ dense ↔ hybrid) without touching generation.
- **Ablatable.** Every "RQ" is a clean, scriptable experiment over the layered system.
- **Reproducible.** All configs live in `configs/`. All experiments are launched from `scripts/`. No "I made it work in a notebook once."
- **Honest.** The audit log records every tool call. The eval suite catches regressions.

---

## Visual diagrams (Mermaid)

These render natively on GitHub. The ASCII diagram above is the portable equivalent for plain-text viewers.

### Layered system flow

```mermaid
flowchart TD
    U[User query] --> API[FastAPI service]
    API --> AG[Agent orchestrator]
    API --> EX[Extraction pipeline]
    API --> QA[Citation QA / RAG]

    AG --> SQL[sql_tool]
    AG --> DOC[doc_search]
    AG --> CODE[code_exec]
    AG --> REP[report]
    AG --> AUD[(audit_log<br/>JSONL or Postgres)]

    QA --> RET[Retrieval Layer<br/>BM25 + Dense + Hybrid + Reranker]
    EX --> RET
    DOC --> RET

    RET --> VEC[(Vector Index<br/>Qdrant / FAISS)]
    VEC -. PQ / OPQ / TurboQuant variants .-> RQ4[RQ4 ablation]

    ING[Ingestion<br/>SEC + transcripts + news + ops docs] --> VEC

    classDef opt fill:#fef3c7,stroke:#a16207
    class RQ4 opt
```

### Agent ReAct loop (single step)

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI
    participant Orch as Orchestrator
    participant Tool as sql_tool / doc_search / code_exec
    participant Audit as Audit log

    Client->>API: POST /v1/agent {question, max_steps}
    API->>Orch: run(question)
    loop until answer or max_steps
        Orch->>Orch: emit tool call (name + JSON args)
        Orch->>Tool: validate schema + execute
        Tool-->>Orch: result dict
        Orch->>Audit: append step record
    end
    Orch-->>API: {trace, audit[]}
    API-->>Client: AgentResponse
```

### Optimization layer (RQ ablations)

```mermaid
flowchart LR
    BASE[baseline_eval] --> LORA[lora_finetune<br/>RQ1]
    BASE --> DPO[dpo_citation_alignment<br/>RQ2]
    BASE --> QUANT[quantization_bench<br/>RQ3]
    BASE --> KV[kv_cache_bench<br/>RQ3]
    BASE --> VQ[vector_quantization_bench<br/>RQ4]
    BASE --> DIS[distillation<br/>RQ5]

    LORA --> QPD[quality_per_dollar<br/>RQ5 Pareto]
    DPO --> QPD
    QUANT --> QPD
    KV --> QPD
    VQ --> QPD
    DIS --> QPD

    QPD --> JSON[(docs/results/phase6_pareto.json)]
```
