# Phase 5 — vector-index quantization (CPU FAISS)

| Config | Docs | Queries | Recall@5 | Recall@10 | MRR@10 | Bytes/vec | Index size | Query p50 (ms) |
|---|---|---|---|---|---|---|---|---|
| flat_fp32 | 320 | 16 | 0.25 | 0.38 | 0.09 | 1536 | 491,520 | 0.02 |
| scalar_int8 | 320 | 16 | 0.25 | 0.38 | 0.09 | 384 | 122,880 | 0.16 |
| ivfpq_m8 | 320 | 16 | 0.25 | 0.38 | 0.23 | 8 | 2,560 | 0.12 |
| ivfpq_m16 | 320 | 16 | 0.25 | 0.38 | 0.23 | 16 | 5,120 | 0.26 |
| ivfpq_m32 | 320 | 16 | 0.25 | 0.38 | 0.23 | 32 | 10,240 | 0.56 |
