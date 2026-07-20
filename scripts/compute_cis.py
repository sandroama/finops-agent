"""Compute confidence intervals for the CPU-measured finops-agent headlines.

This script makes the small-sample nature of the Phase-4 (RQ3) and Phase-5
(RQ4) CPU benchmarks explicit. It is deliberately conservative: **it only
reports an interval when the committed results JSON actually contains the data
needed to compute it.** Where the committed file holds a point estimate with
no underlying sample (e.g. the single hidden-state-overlap cosine), the script
says so rather than inventing resampled variance.

----------------------------------------------------------------------------
What CAN be computed today from ``docs/results/*.json`` (committed aggregates)
----------------------------------------------------------------------------

* **Recall@10 (Phase 5).** ``phase5_vector_quant.json`` records
  ``n_queries`` and a mean ``recall_at_10``. Each of the 16 queries has
  exactly one gold doc-id, so per-query recall is Bernoulli (0 or 1) and the
  reported mean is a **binomial proportion** (successes = round(recall * n)).
  A **Wilson score 95% interval** is therefore exactly recoverable from the
  aggregate — no per-sample array required. We report it, and also the
  Clopper–Pearson (exact) interval for cross-check.

* **Memory reduction (Phase 4 & 5).** Byte counts are deterministic
  (``model_bytes`` / ``bytes_per_vector``). The compression ratio has **no
  sampling variance** — it is reported as an exact point value, not a CI.

----------------------------------------------------------------------------
What CANNOT be computed from the committed aggregates (and why)
----------------------------------------------------------------------------

* **Hidden-state overlap 0.989 (Phase 4).** This is a *single* cosine between
  two 8-dimensional fingerprint vectors (one scalar per model, n=1 derived
  statistic over 8 forward passes that rotate across only 3 prompts). There
  is no i.i.d. sample to resample, so a bootstrap CI is not meaningful from
  the committed file. To put an interval on it you would persist the
  per-call hidden-state means (see ``--schema``) and bootstrap the per-call
  cosine, or — better — measure a downstream task metric over many examples.

* **Latency p50 (Phase 4 & 5).** The benchmark *measures* per-call latencies
  (``torch_quant_bench._measure`` collects ``timings_ms``) but the committed
  JSON only persists the p50/p95 summary, so no CI is computable from the
  committed file. If a future run drops a ``per_call_latency_ms`` array into
  the JSON (schema below), this script will bootstrap a 95% CI for the median
  automatically.

----------------------------------------------------------------------------
Forward-compatible schema (bootstrap auto-activates when present)
----------------------------------------------------------------------------

Run ``python scripts/compute_cis.py --schema`` to print the optional
per-sample keys this script looks for. Drop any of them into the existing
results JSON (alongside the current aggregate keys) and the corresponding
bootstrap CI is reported with no code change:

    phase4_torch_quant.json[*]:
        "per_call_latency_ms": [float, ...]      # -> bootstrap CI for median latency
        "per_call_overlap":    [float, ...]      # -> bootstrap CI for mean overlap
    phase5_vector_quant.json[*]:
        "per_query_recall_at_10": [0|1, ...]     # -> bootstrap CI for mean recall (len == n_queries)
        "per_query_latency_ms":   [float, ...]   # -> bootstrap CI for median query latency

Usage
-----
    python scripts/compute_cis.py                 # human-readable report
    python scripts/compute_cis.py --json          # machine-readable summary
    python scripts/compute_cis.py --schema        # print the optional schema
    python scripts/compute_cis.py --results DIR   # point at a different results dir

Every interval printed is traceable to a committed file; nothing is fabricated.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "docs" / "results"
BOOTSTRAP_ITERS = 10_000
RNG_SEED = 0  # deterministic so the reported CI is reproducible


# --------------------------------------------------------------------------- #
# Analytic intervals (no sampling needed)
# --------------------------------------------------------------------------- #
def wilson_interval(successes: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95%).

    Robust at small n and near 0/1 — the right tool for recall@k over a
    handful of queries. Returns (low, high) clipped to [0, 1].
    """
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def clopper_pearson_interval(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper–Pearson) binomial interval via the Beta quantile.

    Used as an independent cross-check on the Wilson interval. Falls back to
    the Wilson interval if SciPy is unavailable.
    """
    if n == 0:
        return (0.0, 0.0)
    try:
        from scipy.stats import beta  # type: ignore
    except Exception:  # pragma: no cover - scipy is a declared dev dep
        return wilson_interval(successes, n)
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, n - successes + 1))
    high = 1.0 if successes == n else float(beta.ppf(1 - alpha / 2, successes + 1, n - successes))
    return (low, high)


# --------------------------------------------------------------------------- #
# Bootstrap (only used when a real per-sample array is present)
# --------------------------------------------------------------------------- #
def bootstrap_ci(
    sample: list[float],
    statistic: str = "mean",
    iters: int = BOOTSTRAP_ITERS,
    alpha: float = 0.05,
    seed: int = RNG_SEED,
) -> dict[str, Any]:
    """Percentile bootstrap CI for the mean or median of a real sample.

    ``sample`` must be observed per-unit data (per-call latencies, per-query
    recalls). This is never called on fabricated data — callers only invoke
    it when the committed JSON carries the array.
    """
    import numpy as np

    arr = np.asarray(sample, dtype=float)
    n = arr.size
    if n == 0:
        return {"available": False, "reason": "empty sample"}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    resampled = arr[idx]
    if statistic == "median":
        stats = np.median(resampled, axis=1)
        point = float(np.median(arr))
    else:
        stats = resampled.mean(axis=1)
        point = float(arr.mean())
    low = float(np.percentile(stats, 100 * (alpha / 2)))
    high = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return {
        "available": True,
        "statistic": statistic,
        "point": point,
        "ci_low": low,
        "ci_high": high,
        "n": int(n),
        "iters": iters,
        "method": f"percentile bootstrap ({iters} resamples, seed={seed})",
    }


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def _load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def analyze_phase5(results_dir: Path) -> list[dict[str, Any]]:
    """Recall@10 binomial CIs (always) + bootstrap CIs (if per-query arrays exist)."""
    rows = _load_json(results_dir / "phase5_vector_quant.json")
    out: list[dict[str, Any]] = []
    if not rows:
        return out
    for r in rows:
        n = int(r.get("n_queries", 0))
        recall = float(r.get("recall_at_10", 0.0))
        successes = int(round(recall * n))
        entry: dict[str, Any] = {
            "config": r.get("config"),
            "metric": "recall_at_10",
            "point": recall,
            "n_queries": n,
            "successes": successes,
            "binomial_note": (
                "each query has exactly 1 gold doc-id, so per-query recall is "
                "Bernoulli; the mean is a binomial proportion"
            ),
        }
        if n > 0:
            wlo, whi = wilson_interval(successes, n)
            clo, chi = clopper_pearson_interval(successes, n)
            entry["wilson_95"] = [wlo, whi]
            entry["clopper_pearson_95"] = [clo, chi]
        # Bootstrap only if the real per-query array is present.
        per_q = r.get("per_query_recall_at_10")
        if isinstance(per_q, list) and per_q:
            entry["bootstrap_mean_95"] = bootstrap_ci([float(x) for x in per_q], "mean")
        per_lat = r.get("per_query_latency_ms")
        if isinstance(per_lat, list) and per_lat:
            entry["bootstrap_latency_median_95"] = bootstrap_ci(
                [float(x) for x in per_lat], "median"
            )
        out.append(entry)
    return out


def analyze_phase4(results_dir: Path) -> list[dict[str, Any]]:
    """Phase-4 memory ratio (exact) + bootstrap CIs only if per-call arrays exist."""
    rows = _load_json(results_dir / "phase4_torch_quant.json")
    out: list[dict[str, Any]] = []
    if not rows:
        return out
    by_cfg = {r.get("config"): r for r in rows}
    fp32 = by_cfg.get("fp32")
    int8 = by_cfg.get("int8_dynamic")
    if fp32 and int8 and fp32.get("model_bytes"):
        reduction = 1.0 - int8["model_bytes"] / fp32["model_bytes"]
        out.append(
            {
                "config": "int8_dynamic vs fp32",
                "metric": "memory_reduction",
                "point": reduction,
                "exact": True,
                "note": "deterministic byte ratio — no sampling variance, reported as exact",
                "fp32_bytes": fp32["model_bytes"],
                "int8_bytes": int8["model_bytes"],
            }
        )
    for r in rows:
        cfg = r.get("config")
        overlap_entry: dict[str, Any] = {
            "config": cfg,
            "metric": "output_token_overlap",
            "point": float(r.get("output_token_overlap", 0.0)),
            "n_calls": int(r.get("n_calls", 0)),
            "note": (
                "single cosine over an n_calls-dim hidden-state fingerprint "
                "(one scalar per model) — no i.i.d. sample to resample from the "
                "committed file; add 'per_call_overlap' to bootstrap"
            ),
        }
        per_overlap = r.get("per_call_overlap")
        if isinstance(per_overlap, list) and per_overlap:
            overlap_entry["bootstrap_mean_95"] = bootstrap_ci(
                [float(x) for x in per_overlap], "mean"
            )
        out.append(overlap_entry)

        per_lat = r.get("per_call_latency_ms")
        if isinstance(per_lat, list) and per_lat:
            out.append(
                {
                    "config": cfg,
                    "metric": "latency_p50_ms",
                    "bootstrap_median_95": bootstrap_ci([float(x) for x in per_lat], "median"),
                }
            )
    return out


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
SCHEMA_TEXT = """Optional per-sample keys (drop into the existing results JSON to
auto-activate bootstrap CIs — aggregate keys stay unchanged):

  docs/results/phase4_torch_quant.json[*]:
    "per_call_latency_ms": [float, ...]    # bootstrap CI for median latency
    "per_call_overlap":    [float, ...]    # bootstrap CI for mean overlap

  docs/results/phase5_vector_quant.json[*]:
    "per_query_recall_at_10": [0|1, ...]   # bootstrap CI for mean recall (len == n_queries)
    "per_query_latency_ms":   [float, ...] # bootstrap CI for median query latency
"""


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render_text(p4: list[dict[str, Any]], p5: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("finops-agent — confidence intervals for CPU-measured headlines")
    lines.append("=" * 64)
    lines.append("")
    lines.append("Phase 5 (RQ4) — recall@10 binomial CIs")
    lines.append("-" * 40)
    for e in p5:
        if "wilson_95" in e:
            wlo, whi = e["wilson_95"]
            clo, chi = e["clopper_pearson_95"]
            lines.append(
                f"  {e['config']:<12} recall@10 = {e['point']:.3f} "
                f"({e['successes']}/{e['n_queries']})"
            )
            lines.append(
                f"               Wilson 95% CI    [{wlo:.3f}, {whi:.3f}]   width {whi - wlo:.3f}"
            )
            lines.append(
                f"               Clopper-Pearson  [{clo:.3f}, {chi:.3f}] (exact cross-check)"
            )
            if "bootstrap_mean_95" in e:
                b = e["bootstrap_mean_95"]
                lines.append(
                    f"               Bootstrap 95% CI [{b['ci_low']:.3f}, {b['ci_high']:.3f}] "
                    f"(n={b['n']} per-query, {b['method']})"
                )
    lines.append("")
    lines.append("  Note: all 5 index variants share the same per-query gold hits,")
    lines.append("  so they share one recall CI. n=16 queries is small; the CI is wide")
    lines.append("  by construction (see 'What would strengthen this' in EVALUATION_REPORT).")
    lines.append("")
    lines.append("Phase 4 (RQ3) — memory & overlap")
    lines.append("-" * 40)
    for e in p4:
        if e["metric"] == "memory_reduction":
            lines.append(
                f"  memory reduction = {_fmt_pct(e['point'])} "
                f"({e['fp32_bytes']:,} -> {e['int8_bytes']:,} bytes) — EXACT, no CI"
            )
        elif e["metric"] == "output_token_overlap":
            line = f"  {e['config']:<14} overlap = {e['point']:.4f} (n_calls={e['n_calls']})"
            if "bootstrap_mean_95" in e:
                b = e["bootstrap_mean_95"]
                line += f"  bootstrap 95% CI [{b['ci_low']:.4f}, {b['ci_high']:.4f}]"
            else:
                line += "  — point estimate; no resamplable sample in committed JSON"
            lines.append(line)
        elif e["metric"] == "latency_p50_ms" and "bootstrap_median_95" in e:
            b = e["bootstrap_median_95"]
            lines.append(
                f"  {e['config']:<14} latency p50 bootstrap 95% CI "
                f"[{b['ci_low']:.2f}, {b['ci_high']:.2f}] ms (n={b['n']} calls)"
            )
    lines.append("")
    lines.append("All intervals trace to committed docs/results/*.json. Where a CI is")
    lines.append("not shown, the per-sample data needed to compute it is not in the")
    lines.append("committed file (run with --schema to see how to add it).")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS_DIR, help="results dir")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    ap.add_argument(
        "--schema", action="store_true", help="print optional per-sample schema and exit"
    )
    args = ap.parse_args()

    if args.schema:
        print(SCHEMA_TEXT)
        return 0

    p4 = analyze_phase4(args.results)
    p5 = analyze_phase5(args.results)

    if args.json:
        print(json.dumps({"phase4": p4, "phase5": p5}, indent=2))
    else:
        print(render_text(p4, p5))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
