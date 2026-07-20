"""Quantization benchmark harness (RQ3).

What's *runnable today* (CPU, no GPU required):

  * ``benchmark_backends()`` — measures end-to-end extraction latency, tokens/s,
    and JSON-validity across the available LLM backends. The mock backend gives
    the latency-floor; OpenAI/Anthropic give the cost ceiling.
  * Vector-index quantization (RQ4) lives in ``vector_quantization_bench.py``.

What lands in **Phase 4** (GPU required):

  * ``benchmark_quant_variants()`` — same prompt set across FP16 / int8 (bnb)
    / int4 NF4 (bnb) / GPTQ-4bit / AWQ-4bit. Reports latency p50/p95, peak
    VRAM, max usable context, extraction-F1 retention, hallucination rate.

The CPU path is *not* a substitute for the GPU runs — it just keeps the
benchmark protocol exercised and the schemas stable while you wait for compute.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from loguru import logger

from finops.evaluation.extraction_eval import evaluate
from finops.extraction.extract_signals import extract
from finops.extraction.llm_backend import LLMBackend, get_backend
from finops.extraction.signal_schema import (
    EventType,
    ExtractionOutput,
    FinancialSignal,
    Sentiment,
)


@dataclass(frozen=True)
class BenchExample:
    source_id: str
    text: str
    gold: ExtractionOutput


@dataclass
class BenchResult:
    backend: str
    model: str
    n_examples: int
    latency_p50_ms: float
    latency_p95_ms: float
    throughput_per_s: float
    json_validity_rate: float
    event_f1: float
    hallucination_rate: float
    notes: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def default_examples() -> list[BenchExample]:
    """A 5-passage benchmark set covering the most common event types."""
    rows = [
        (
            "AAPL",
            EventType.MARGIN_PRESSURE,
            Sentiment.NEGATIVE,
            "Apple lowered gross margin guidance for the upcoming quarter due to elevated input costs.",
        ),
        (
            "MSFT",
            EventType.GUIDANCE_CHANGE,
            Sentiment.POSITIVE,
            "Microsoft raised revenue guidance for fiscal Q3 citing strong cloud-services growth.",
        ),
        (
            "NVDA",
            EventType.SUPPLY_CHAIN,
            Sentiment.NEGATIVE,
            "Nvidia disclosed a supply-chain risk affecting GPU shipments in the second half.",
        ),
        (
            "GOOGL",
            EventType.LITIGATION,
            Sentiment.NEGATIVE,
            "Alphabet faces an updated antitrust complaint focused on default-search-engine placement.",
        ),
        (
            "AMZN",
            EventType.PRODUCT_LAUNCH,
            Sentiment.POSITIVE,
            "Amazon announced an enhanced same-day delivery tier in 12 additional metros.",
        ),
    ]
    return [
        BenchExample(
            source_id=f"{ticker}_bench",
            text=text,
            gold=ExtractionOutput(
                source_id=f"{ticker}_bench",
                signals=[
                    FinancialSignal(
                        ticker=ticker,
                        event_type=event,
                        sentiment=sent,
                        evidence=text,
                        confidence=0.9,
                    )
                ],
            ),
        )
        for ticker, event, sent, text in rows
    ]


def benchmark_one(
    backend: LLMBackend,
    examples: Sequence[BenchExample],
    *,
    label: str | None = None,
    notes: str = "",
) -> BenchResult:
    """Run extraction on every example, time each call, aggregate metrics."""
    timings_ms: list[float] = []
    results = []
    sources = []
    golds = []
    for ex in examples:
        t0 = time.perf_counter()
        r = extract(ex.text, ex.source_id, backend)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        results.append(r)
        sources.append(ex.text)
        golds.append(ex.gold)

    metrics = evaluate(results, golds, sources)

    p50 = statistics.median(timings_ms)
    p95 = sorted(timings_ms)[max(0, int(0.95 * len(timings_ms)) - 1)]
    total_s = sum(timings_ms) / 1000.0
    throughput = (len(examples) / total_s) if total_s > 0 else float("inf")

    return BenchResult(
        backend=label or results[0].backend,
        model=results[0].model,
        n_examples=len(examples),
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        throughput_per_s=throughput,
        json_validity_rate=metrics.json_validity_rate,
        event_f1=metrics.event_type_f1,
        hallucination_rate=metrics.hallucination_rate,
        notes=notes,
    )


def benchmark_backends(
    backends: Iterable[str] = ("mock",),
    examples: Sequence[BenchExample] | None = None,
) -> list[BenchResult]:
    """End-to-end backend comparison on the standard benchmark set.

    Defaults to ``("mock",)`` so it runs offline. Pass ``("mock", "openai",
    "anthropic")`` if API keys are configured.
    """
    examples = examples or default_examples()
    results: list[BenchResult] = []
    for name in backends:
        try:
            backend = get_backend(name)
        except RuntimeError as e:
            logger.warning(f"skipping backend={name}: {e}")
            continue
        logger.info(f"Benchmarking backend={name}…")
        results.append(
            benchmark_one(
                backend,
                examples,
                label=name,
                notes="api" if name != "mock" else "offline",
            )
        )
    return results


def write_report(results: Sequence[BenchResult], out_path: Path | str) -> Path:
    """Persist the benchmark as a small markdown table next to its JSON dump."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([r.as_dict() for r in results], indent=2))
    md_path = out_path.with_suffix(".md")

    header = (
        "| Backend | Model | N | p50 (ms) | p95 (ms) | tok/s | JSON | F1 | Halluc |\n"
        "|---|---|---|---|---|---|---|---|---|"
    )
    rows = [
        f"| {r.backend} | `{r.model}` | {r.n_examples} | {r.latency_p50_ms:.0f} | "
        f"{r.latency_p95_ms:.0f} | {r.throughput_per_s:.1f} | "
        f"{r.json_validity_rate:.0%} | {r.event_f1:.2f} | {r.hallucination_rate:.0%} |"
        for r in results
    ]
    md_path.write_text(
        "# Backend latency / quality benchmark\n\n" + header + "\n" + "\n".join(rows) + "\n"
    )
    return md_path


# --------------------------------------------------------------------------- #
# Phase-4 GPU stub
# --------------------------------------------------------------------------- #


def benchmark_quant_variants(*args, **kwargs):  # noqa: D401 — signature TBD
    """GPU stub for the FP16 / int8 / int4 / KV-cache quant ablation.

    This is an **intentional, unimplemented placeholder** — the NF4 / GPTQ /
    AWQ / KV-cache variants are GPU-only and have not been run, so it raises
    rather than returning fabricated numbers. The *protocol* it will run is:

        for variant in {fp16, bnb_8bit, bnb_4bit_nf4, gptq_4bit}:
            for kv_dtype in {fp16, fp8}:
                run prompt set, record (latency, vram, F1, halluc)
        plot Pareto.

    What IS measured today, on CPU:
      * ``torch_quant_bench.run_torch_quant_bench`` — the real Phase-4 RQ3
        int8-dynamic floor (the 47.5% memory cut at 0.989 overlap).
      * ``benchmark_backends`` (this module) — end-to-end backend latency /
        JSON-validity on the standard prompt set.

    See ``docs/research_questions.md#rq3`` for the GPU pass criterion and
    ``NEXT_STEPS.md`` for the unblock plan.
    """
    raise NotImplementedError(
        "Phase 4 GPU ablation (NF4/GPTQ/AWQ/KV-cache) — needs GPU and is not run. "
        "The measured CPU floor is `torch_quant_bench.run_torch_quant_bench`; "
        "`benchmark_backends` is the CPU-runnable backend comparison."
    )


def main() -> int:
    """CLI: ``python -m finops.llm_optimization.quantization_bench``."""
    results = benchmark_backends(["mock"])
    out = write_report(results, "docs/results/phase1_backend_bench.json")
    logger.info(f"Wrote {out}")
    for r in results:
        logger.info(
            f"  {r.backend} | p50 {r.latency_p50_ms:.0f}ms | "
            f"throughput {r.throughput_per_s:.1f}/s | JSON {r.json_validity_rate:.0%}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
