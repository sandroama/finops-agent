"""Phase 4 — CPU dynamic quantization benchmark (RQ3).

The full FP16 → 8-bit → 4-bit → KV-cache table requires GPU. On a CPU box we
can still measure a real signal: PyTorch's `torch.quantization.quantize_dynamic`
on a transformer block produces real int8 weights + int8 matmuls and reports
real latency / size / accuracy numbers.

This is *not* a substitute for the GPU table (NF4 / GPTQ / AWQ have very
different quality / latency profiles than torch dynamic). It's the
CPU-runnable floor that exercises the protocol and produces honest numbers.

The full GPU table lives in `quantization_bench.py:benchmark_quant_variants`
(currently raises NotImplementedError).
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass
class QuantBenchRow:
    config: str  # "fp32" or "int8_dynamic"
    n_calls: int
    latency_p50_ms: float
    latency_p95_ms: float
    model_bytes: int
    output_token_overlap: float  # (model_a, model_b) cosine over hidden states; fp32 → 1.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _model_size_on_disk(model) -> int:
    """Approximate parameter byte count (sum of tensor.nelement * element_size)."""
    total = 0
    for p in model.parameters():
        total += p.nelement() * p.element_size()
    for b in model.buffers():
        total += b.nelement() * b.element_size()
    return total


def _measure(model, tokenizer, prompts: list[str], n_calls: int = 8) -> dict[str, Any]:
    """Time forward passes; return per-call latency in ms + last-hidden-mean."""
    import torch

    timings_ms: list[float] = []
    last_hidden_means: list[float] = []
    model.eval()
    with torch.no_grad():
        for i in range(n_calls):
            prompt = prompts[i % len(prompts)]
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64)
            t0 = time.perf_counter()
            out = model(**inputs, output_hidden_states=True)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
            last_hidden_means.append(float(out.hidden_states[-1].mean()))

    return {
        "p50": statistics.median(timings_ms),
        "p95": sorted(timings_ms)[max(0, int(0.95 * len(timings_ms)) - 1)],
        "fingerprint": last_hidden_means,
    }


def _hidden_state_overlap(a: list[float], b: list[float]) -> float:
    """Cosine over hidden-state-mean fingerprints — proxy for output-stability."""
    import math

    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


def run_torch_quant_bench(
    *,
    base_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    n_calls: int = 8,
    out_dir: Path | str = "docs/results",
) -> list[QuantBenchRow]:
    """Run fp32 vs torch.quantize_dynamic int8 and return both rows.

    Defaults to ``all-MiniLM-L6-v2`` (22M params) because:
      1. GPT-2-family models use ``transformers.pytorch_utils.Conv1D`` (not
         ``nn.Linear``) and dynamic quantization would silently no-op.
      2. all-MiniLM ships a fast tokenizer (no sentencepiece dep).
      3. It's already in our embed cache from the retrieval tests.
    """
    try:
        import torch
        from torch.ao.quantization import quantize_dynamic
        from transformers import AutoModel, AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise ImportError("torch + transformers required.") from e

    # macOS arm64 only ships qnnpack; explicitly select it so quantized ops
    # have a backend.
    if "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"
    elif "fbgemm" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "fbgemm"

    logger.info(f"loading {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    fp32 = AutoModel.from_pretrained(base_model)

    logger.info("dynamic quant → int8 (Linear layers)")
    int8 = quantize_dynamic(fp32, {torch.nn.Linear}, dtype=torch.qint8)

    prompts = [
        "Apple Inc. lowered margin guidance for Q4 due to higher input costs.",
        "Microsoft raised revenue guidance for fiscal Q3 citing cloud growth.",
        "Nvidia disclosed a supply-chain risk affecting GPU shipments.",
    ]

    fp32_stats = _measure(fp32, tokenizer, prompts, n_calls=n_calls)
    int8_stats = _measure(int8, tokenizer, prompts, n_calls=n_calls)

    overlap_fp32 = 1.0  # self-overlap is always 1.0 by definition
    overlap_int8 = _hidden_state_overlap(fp32_stats["fingerprint"], int8_stats["fingerprint"])

    rows = [
        QuantBenchRow(
            config="fp32",
            n_calls=n_calls,
            latency_p50_ms=fp32_stats["p50"],
            latency_p95_ms=fp32_stats["p95"],
            model_bytes=_model_size_on_disk(fp32),
            output_token_overlap=overlap_fp32,
        ),
        QuantBenchRow(
            config="int8_dynamic",
            n_calls=n_calls,
            latency_p50_ms=int8_stats["p50"],
            latency_p95_ms=int8_stats["p95"],
            model_bytes=_model_size_on_disk(int8),
            output_token_overlap=overlap_int8,
        ),
    ]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase4_torch_quant.json").write_text(
        json.dumps([r.as_dict() for r in rows], indent=2)
    )

    md = ["# Phase 4 — torch dynamic quantization (CPU)\n"]
    md.append("| Config | N calls | p50 (ms) | p95 (ms) | Bytes | Output overlap |")
    md.append("|---|---|---|---|---|---|")
    for r in rows:
        md.append(
            f"| {r.config} | {r.n_calls} | {r.latency_p50_ms:.2f} | "
            f"{r.latency_p95_ms:.2f} | {r.model_bytes:,} | "
            f"{r.output_token_overlap:.4f} |"
        )
    (out_dir / "phase4_torch_quant.md").write_text("\n".join(md) + "\n")

    return rows


def main() -> int:
    rows = run_torch_quant_bench()
    for r in rows:
        logger.info(
            f"  {r.config:<14} p50={r.latency_p50_ms:.2f}ms  "
            f"bytes={r.model_bytes:,}  "
            f"overlap={r.output_token_overlap:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
