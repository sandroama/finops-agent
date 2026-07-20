"""Phase 6 — quality-per-dollar Pareto frontier (RQ5).

Aggregates the per-phase JSON results from `docs/results/` into a single
config × cost-per-1k-answers Pareto frontier. Each phase contributes one
or more configs:

    Phase 4 (torch_quant)   — fp32, int8_dynamic
    Phase 5 (vector_quant)  — flat_fp32, scalar_int8, ivfpq_m{8,16,32}
    Phase 6 (distillation)  — teacher, student

Each config gets a synthesized cost-per-answer estimate based on the
measured latency + index-bytes + a fixed compute price per second. Quality
is the composite score — we use answer-fingerprint overlap (Phase 4) and
recall@10 (Phase 5) since those are the per-phase outputs we have.

The full Pareto chart needs the LoRA + DPO + distillation quality numbers
*against a held-out eval set*, which requires GPU. This module ships the
**aggregator**; the GPU cells slot in as the per-phase JSONs land.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from loguru import logger

# Approximate compute prices for the synthesized $/answer column.
# CPU: $0.001/sec (~$3.60/hr — a generous Mac mini equivalent)
# T4 GPU (when needed): ~$0.000175/sec (HF Spaces T4 small ≈ $0.63/hr)
CPU_PRICE_PER_SEC = 0.001
GPU_PRICE_PER_SEC = 0.000175


@dataclass
class ParetoRow:
    config: str
    quality: float  # composite score in [0, 1]; 0.5×fingerprint + 0.5×recall@10
    latency_ms: float
    bytes_per_unit: int
    cost_per_1k_answers_usd: float
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def aggregate(results_dir: Path | str = "docs/results") -> list[ParetoRow]:
    """Build the Pareto rows from whatever per-phase JSONs are on disk."""
    results_dir = Path(results_dir)
    rows: list[ParetoRow] = []

    # ---- Phase 4 — torch quantization
    quant = _load_json(results_dir / "phase4_torch_quant.json")
    if quant:
        for r in quant:
            quality = float(r.get("output_token_overlap", 0.0))
            latency_ms = float(r.get("latency_p50_ms", 0.0))
            bytes_ = int(r.get("model_bytes", 0))
            cost = (latency_ms / 1000.0) * CPU_PRICE_PER_SEC * 1000  # $/1k calls
            rows.append(
                ParetoRow(
                    config=f"phase4:{r['config']}",
                    quality=quality,
                    latency_ms=latency_ms,
                    bytes_per_unit=bytes_,
                    cost_per_1k_answers_usd=cost,
                    notes="model bytes; quality = hidden-state-overlap",
                )
            )

    # ---- Phase 5 — vector quantization
    vec = _load_json(results_dir / "phase5_vector_quant.json")
    if vec:
        for r in vec:
            quality = float(r.get("recall_at_10", 0.0))
            latency_ms = float(r.get("p50_query_ms", 0.0))
            bytes_ = int(r.get("bytes_per_vector", 0))
            cost = (latency_ms / 1000.0) * CPU_PRICE_PER_SEC * 1000
            rows.append(
                ParetoRow(
                    config=f"phase5:{r['config']}",
                    quality=quality,
                    latency_ms=latency_ms,
                    bytes_per_unit=bytes_,
                    cost_per_1k_answers_usd=cost,
                    notes="bytes/vec; quality = recall@10",
                )
            )

    # ---- Phase 6 — distillation
    distill_path = (
        next(results_dir.parent.parent.glob("checkpoints/distill_*/distill_summary.json"), None)
        if (results_dir.parent.parent / "checkpoints").exists()
        else None
    )
    if distill_path:
        d = _load_json(distill_path)
        if d:
            rows.append(
                ParetoRow(
                    config=f"phase6:teacher_{d.get('teacher_model', '?').split('/')[-1]}",
                    quality=1.0,
                    latency_ms=0.0,
                    bytes_per_unit=0,
                    cost_per_1k_answers_usd=0.0,
                    notes="teacher reference",
                )
            )
            rows.append(
                ParetoRow(
                    config=f"phase6:student_{d.get('student_model', '?').split('/')[-1]}",
                    quality=max(0.0, 1.0 - float(d.get("final_loss", 0.0))),
                    latency_ms=0.0,
                    bytes_per_unit=0,
                    cost_per_1k_answers_usd=0.0,
                    notes=f"distilled (final_loss={d.get('final_loss', 0):.4f})",
                )
            )

    return rows


def _phase(config: str) -> str:
    return config.split(":", 1)[0]


def is_degenerate(row: ParetoRow) -> bool:
    """Protocol-proof placeholder rows with no measured latency or cost.

    E.g. the phase-6 tiny-gpt2 teacher/student rows carry latency=0, cost=$0 —
    without this guard they'd "dominate" every measured config for free.
    """
    return row.latency_ms == 0.0 and row.cost_per_1k_answers_usd == 0.0


def is_dominated(row: ParetoRow, others: list[ParetoRow]) -> bool:
    """A row is Pareto-dominated if some other row beats it on every axis
    (higher quality, lower latency, lower memory, lower cost) — strictly on
    at least one.

    Frontiers are computed **per phase**: quality metrics are incomparable
    across phases (hidden-state-overlap vs. recall@10 vs. distill-loss), so
    only rows sharing the same ``phaseN:`` prefix can dominate each other.
    Degenerate rows (see :func:`is_degenerate`) never dominate anything.
    """
    for o in others:
        if o is row or _phase(o.config) != _phase(row.config) or is_degenerate(o):
            continue
        if (
            o.quality >= row.quality
            and o.latency_ms <= row.latency_ms
            and o.bytes_per_unit <= row.bytes_per_unit
            and o.cost_per_1k_answers_usd <= row.cost_per_1k_answers_usd
            and (
                o.quality > row.quality
                or o.latency_ms < row.latency_ms
                or o.bytes_per_unit < row.bytes_per_unit
                or o.cost_per_1k_answers_usd < row.cost_per_1k_answers_usd
            )
        ):
            return True
    return False


def write_report(rows: list[ParetoRow], out_dir: Path | str = "docs/results") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Group rows by phase for readability
    rows_sorted = sorted(rows, key=lambda r: r.config)
    md = ["# Phase 6 — quality-per-dollar Pareto (RQ5)\n"]
    md.append(
        "Aggregated across the per-phase JSONs in `docs/results/`. Costs use "
        f"a synthetic CPU price of ${CPU_PRICE_PER_SEC}/s. Quality is "
        "phase-specific: hidden-state-overlap for Phase 4, recall@10 for "
        "Phase 5 — so frontiers are computed **per phase** (cross-phase "
        "quality numbers are incomparable). Rows with no measured "
        "latency/cost (protocol-proof placeholders, e.g. the tiny-gpt2 "
        "distillation pair) are marked *n/a* and excluded from the frontier. "
        "The Phase-2 / 3 / 6-real columns slot in as the GPU runs land.\n"
    )
    md.append(
        "| Config | Quality | Latency (ms) | Bytes/unit | $/1k answers | On Pareto? | Notes |"
    )
    md.append("|---|---|---|---|---|---|---|")
    for r in rows_sorted:
        if is_degenerate(r):
            on_pareto = "n/a"
        else:
            on_pareto = "✅" if not is_dominated(r, rows) else "—"
        md.append(
            f"| `{r.config}` | {r.quality:.4f} | {r.latency_ms:.2f} | "
            f"{r.bytes_per_unit:,} | ${r.cost_per_1k_answers_usd:.4f} | "
            f"{on_pareto} | {r.notes} |"
        )

    out_md = out_dir / "phase6_pareto.md"
    out_md.write_text("\n".join(md) + "\n")

    out_json = out_dir / "phase6_pareto.json"
    out_json.write_text(json.dumps([r.as_dict() for r in rows_sorted], indent=2))
    return out_md


def main() -> int:
    rows = aggregate()
    out = write_report(rows)
    logger.info(f"wrote {out} ({len(rows)} configs)")
    for r in rows:
        on = " " if is_degenerate(r) else ("★" if not is_dominated(r, rows) else " ")
        logger.info(
            f"  {on} {r.config:<32} q={r.quality:.4f}  "
            f"lat={r.latency_ms:.2f}ms  ${r.cost_per_1k_answers_usd:.4f}/1k"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
