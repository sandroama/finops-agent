"""Extract structured financial signals from text or a UTF-8 file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from finops.extraction.extract_signals import extract
from finops.extraction.llm_backend import get_backend


def build_parser() -> argparse.ArgumentParser:
    """Build the ``finops-extract`` argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="passage to extract")
    source.add_argument("--file", type=Path, help="UTF-8 text file to extract")
    source.add_argument("--stdin", action="store_true", help="read the passage from stdin")
    parser.add_argument("--source-id", default="cli")
    parser.add_argument("--backend", choices=("mock", "openai", "anthropic"), default="mock")
    parser.add_argument("--max-retries", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one extraction and emit a stable JSON envelope."""
    args = build_parser().parse_args(argv)
    if args.max_retries < 0:
        raise SystemExit("--max-retries cannot be negative")
    if args.file is not None:
        passage = args.file.read_text(encoding="utf-8")
    elif args.stdin:
        passage = sys.stdin.read()
    else:
        passage = args.text
    if not passage or not passage.strip():
        raise SystemExit("input passage is empty")

    result = extract(
        passage.strip(),
        args.source_id,
        get_backend(args.backend),
        max_retries=args.max_retries,
    )
    payload = {
        "output": result.output.model_dump(mode="json"),
        "diagnostics": {
            "backend": result.backend,
            "model": result.model,
            "json_valid_first_try": result.json_valid_first_try,
            "retries": result.retries,
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
