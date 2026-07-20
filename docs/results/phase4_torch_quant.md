# Phase 4 — torch dynamic quantization (CPU)

| Config | N calls | p50 (ms) | p95 (ms) | Bytes | Output overlap |
|---|---|---|---|---|---|
| fp32 | 8 | 6.52 | 11.94 | 90,861,056 | 1.0000 |
| int8_dynamic | 8 | 6.53 | 7.06 | 47,719,424 | 0.9890 |
