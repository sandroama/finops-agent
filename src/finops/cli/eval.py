"""Evaluate a JSONL extraction corpus with a selected backend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finops.data.training_records import load_extraction_records
from finops.evaluation.extraction_eval import evaluate
from finops.extraction.extract_signals import extract
from finops.extraction.llm_backend import get_backend


def build_parser() -> argparse.ArgumentParser:
    """Build the ``finops-eval`` argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="validated extraction JSONL")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test")
    parser.add_argument("--backend", choices=("mock", "openai", "anthropic"), default="mock")
    parser.add_argument("--output", type=Path, help="optional metrics JSON path")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run extraction over one frozen split and write aggregate metrics."""
    args = build_parser().parse_args(argv)
    records = [r for r in load_extraction_records(args.corpus) if r.split == args.split]
    if not records:
        raise SystemExit(f"no records found for split {args.split!r}")
    backend = get_backend(args.backend)
    predictions = [extract(r.passage, r.source_id, backend) for r in records]
    metrics = evaluate(
        predictions,
        [r.gold for r in records],
        [r.passage for r in records],
    ).as_dict()
    payload = {
        "corpus": str(args.corpus),
        "split": args.split,
        "backend": args.backend,
        "n_examples": len(records),
        "metrics": metrics,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
