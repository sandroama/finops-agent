"""Tests for the Phase-6 Pareto aggregator."""

import json
from pathlib import Path

from finops.llm_optimization.quality_per_dollar import (
    ParetoRow,
    aggregate,
    is_degenerate,
    is_dominated,
    write_report,
)


def test_pareto_row_serializes():
    r = ParetoRow(
        config="x",
        quality=0.9,
        latency_ms=10.0,
        bytes_per_unit=128,
        cost_per_1k_answers_usd=0.01,
    )
    d = r.as_dict()
    assert d["quality"] == 0.9
    assert d["bytes_per_unit"] == 128


def test_dominance_detection():
    rows = [
        ParetoRow(
            "p4:a", quality=0.9, latency_ms=10, bytes_per_unit=64, cost_per_1k_answers_usd=0.01
        ),
        ParetoRow(
            "p4:b", quality=0.8, latency_ms=20, bytes_per_unit=128, cost_per_1k_answers_usd=0.02
        ),  # dominated by a
        ParetoRow(
            "p4:c", quality=0.95, latency_ms=50, bytes_per_unit=64, cost_per_1k_answers_usd=0.10
        ),  # higher q, higher cost — Pareto
    ]
    assert is_dominated(rows[1], rows)
    assert not is_dominated(rows[0], rows)
    assert not is_dominated(rows[2], rows)


def test_dominance_is_per_phase():
    """Cross-phase quality metrics are incomparable — a perfect phase6 row
    must not knock a phase5 row off the frontier."""
    rows = [
        ParetoRow(
            "phase5:flat",
            quality=0.375,
            latency_ms=0.02,
            bytes_per_unit=1536,
            cost_per_1k_answers_usd=0.00002,
        ),
        ParetoRow(
            "phase6:teacher",
            quality=1.0,
            latency_ms=0.01,
            bytes_per_unit=1,
            cost_per_1k_answers_usd=0.00001,
        ),
    ]
    assert not is_dominated(rows[0], rows)


def test_degenerate_rows_never_dominate_and_are_flagged():
    """Rows with latency=0 and cost=$0 (protocol-proof placeholders, e.g. the
    tiny-gpt2 teacher) are degenerate: excluded from the frontier and unable
    to dominate measured rows even within their own phase."""
    teacher = ParetoRow(
        "phase6:teacher",
        quality=1.0,
        latency_ms=0.0,
        bytes_per_unit=0,
        cost_per_1k_answers_usd=0.0,
    )
    measured = ParetoRow(
        "phase6:student_real",
        quality=0.9,
        latency_ms=5.0,
        bytes_per_unit=100,
        cost_per_1k_answers_usd=0.005,
    )
    rows = [teacher, measured]
    assert is_degenerate(teacher)
    assert not is_degenerate(measured)
    assert not is_dominated(measured, rows)


def test_write_report_marks_degenerate_rows_na(tmp_path: Path):
    rows = [
        ParetoRow("phase6:teacher_tiny-gpt2", 1.0, 0.0, 0, 0.0),
        ParetoRow("phase4:fp32", 1.0, 5.0, 1000, 0.005),
    ]
    out_md = write_report(rows, out_dir=tmp_path)
    text = out_md.read_text()
    line = next(ln for ln in text.splitlines() if "teacher_tiny-gpt2" in ln)
    assert "n/a" in line


def test_aggregate_produces_rows_when_jsons_exist(tmp_path: Path):
    """Drop a fake phase4 + phase5 JSON, aggregate, expect rows back."""
    (tmp_path / "phase4_torch_quant.json").write_text(
        json.dumps(
            [
                {
                    "config": "fp32",
                    "output_token_overlap": 1.0,
                    "latency_p50_ms": 5.0,
                    "model_bytes": 1000,
                },
                {
                    "config": "int8_dynamic",
                    "output_token_overlap": 0.99,
                    "latency_p50_ms": 3.0,
                    "model_bytes": 250,
                },
            ]
        )
    )
    (tmp_path / "phase5_vector_quant.json").write_text(
        json.dumps(
            [
                {
                    "config": "flat_fp32",
                    "recall_at_10": 0.9,
                    "p50_query_ms": 0.1,
                    "bytes_per_vector": 1536,
                },
                {
                    "config": "ivfpq_m8",
                    "recall_at_10": 0.9,
                    "p50_query_ms": 0.2,
                    "bytes_per_vector": 8,
                },
            ]
        )
    )
    rows = aggregate(results_dir=tmp_path)
    configs = {r.config for r in rows}
    assert "phase4:fp32" in configs
    assert "phase4:int8_dynamic" in configs
    assert "phase5:flat_fp32" in configs
    assert "phase5:ivfpq_m8" in configs


def test_write_report_emits_md(tmp_path: Path):
    """Aggregator's report writer produces the markdown table."""
    rows = [
        ParetoRow("phase4:fp32", 1.0, 5.0, 1000, 0.005),
        ParetoRow("phase4:int8", 0.99, 3.0, 250, 0.003),
    ]
    out_md = write_report(rows, out_dir=tmp_path)
    assert out_md.exists()
    text = out_md.read_text()
    assert "Pareto" in text
    assert "phase4:fp32" in text
