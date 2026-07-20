"""Download SEC filings with an explicit, auditable command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from finops.ingestion.sec_loader import download_filings


def build_parser() -> argparse.ArgumentParser:
    """Build the ``finops-ingest`` argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tickers", nargs="+", help="SEC ticker symbols, for example AAPL MSFT")
    parser.add_argument(
        "--form",
        action="append",
        dest="forms",
        help="SEC form type; repeat as needed (default: 10-K and 10-Q)",
    )
    parser.add_argument("--limit", type=int, default=2, help="maximum filings per ticker/form")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run SEC ingestion and print the resulting directory."""
    args = build_parser().parse_args(argv)
    if args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    out = download_filings(
        tuple(t.upper() for t in args.tickers),
        filing_types=tuple(args.forms or ("10-K", "10-Q")),
        limit_per_ticker=args.limit,
        download_dir=args.data_dir,
    )
    print(out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
