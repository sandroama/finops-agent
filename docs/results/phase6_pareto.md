# Phase 6 — quality-per-dollar Pareto (RQ5)

Aggregated across the per-phase JSONs in `docs/results/`. Costs use a synthetic CPU price of $0.001/s. Quality is phase-specific: hidden-state-overlap for Phase 4, recall@10 for Phase 5 — so frontiers are computed **per phase** (cross-phase quality numbers are incomparable). Rows with no measured latency/cost (protocol-proof placeholders, e.g. the tiny-gpt2 distillation pair) are marked *n/a* and excluded from the frontier. The Phase-2 / 3 / 6-real columns slot in as the GPU runs land.

| Config | Quality | Latency (ms) | Bytes/unit | $/1k answers | On Pareto? | Notes |
|---|---|---|---|---|---|---|
| `phase4:fp32` | 1.0000 | 6.52 | 90,861,056 | $0.0065 | ✅ | model bytes; quality = hidden-state-overlap |
| `phase4:int8_dynamic` | 0.9890 | 6.53 | 47,719,424 | $0.0065 | ✅ | model bytes; quality = hidden-state-overlap |
| `phase5:flat_fp32` | 0.3750 | 0.02 | 1,536 | $0.0000 | ✅ | bytes/vec; quality = recall@10 |
| `phase5:ivfpq_m16` | 0.3750 | 0.26 | 16 | $0.0003 | — | bytes/vec; quality = recall@10 |
| `phase5:ivfpq_m32` | 0.3750 | 0.56 | 32 | $0.0006 | — | bytes/vec; quality = recall@10 |
| `phase5:ivfpq_m8` | 0.3750 | 0.12 | 8 | $0.0001 | ✅ | bytes/vec; quality = recall@10 |
| `phase5:scalar_int8` | 0.3750 | 0.16 | 384 | $0.0002 | — | bytes/vec; quality = recall@10 |
| `phase6:student_tiny-gpt2` | 0.9976 | 0.00 | 0 | $0.0000 | n/a | distilled (final_loss=0.0024) |
| `phase6:teacher_tiny-gpt2` | 1.0000 | 0.00 | 0 | $0.0000 | n/a | teacher reference |
