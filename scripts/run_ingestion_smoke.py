"""Smoke-test the ingestion pipeline end-to-end on a tiny ticker list.

Run:
    python scripts/run_ingestion_smoke.py
"""

from __future__ import annotations

from dotenv import load_dotenv
from loguru import logger

from finops.ingestion.sec_loader import download_filings


def main() -> None:
    load_dotenv()
    logger.info("Smoke test: pulling 1 filing for 3 tickers...")
    out = download_filings(("AAPL", "MSFT", "NVDA"), limit_per_ticker=1)
    logger.info(f"Smoke test OK. Output: {out}")


if __name__ == "__main__":
    main()
