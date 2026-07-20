"""SEC EDGAR loader.

Phase 1 task: pull 10-K / 10-Q / 8-K filings for a ticker list.

Uses the `sec-edgar-downloader` package, which is the lightest path. EDGAR
requires a User-Agent string identifying the user — set SEC_EDGAR_USER_AGENT
in .env (the `request_user_agent` arg below pulls from there).
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from loguru import logger


def download_filings(
    tickers: Iterable[str],
    filing_types: tuple[str, ...] = ("10-K", "10-Q"),
    limit_per_ticker: int = 2,
    download_dir: Path | str | None = None,
) -> Path:
    """Download SEC filings for the given tickers.

    Args:
        tickers: e.g. ("AAPL", "MSFT", "NVDA")
        filing_types: SEC form types
        limit_per_ticker: cap per ticker × filing_type to keep dev cheap
        download_dir: defaults to $DATA_DIR/sec_filings

    Returns:
        The download directory path.
    """
    try:
        from sec_edgar_downloader import Downloader
    except ImportError as e:
        raise ImportError("sec-edgar-downloader not installed. Run: pip install -e '.[dev]'") from e

    user_agent = os.getenv("SEC_EDGAR_USER_AGENT")
    if not user_agent:
        raise RuntimeError(
            "Set SEC_EDGAR_USER_AGENT in .env (per EDGAR access policy). "
            "Format: 'YourName your.email@example.com'"
        )

    name, email = (user_agent.split(maxsplit=1) + [""])[:2]
    download_dir = Path(download_dir or os.getenv("DATA_DIR", "./data")) / "sec_filings"
    download_dir.mkdir(parents=True, exist_ok=True)

    dl = Downloader(name or "finops-research", email or "research@example.com", str(download_dir))

    for ticker in tickers:
        for ft in filing_types:
            logger.info(f"Downloading {ft} for {ticker} (limit={limit_per_ticker})")
            try:
                dl.get(ft, ticker, limit=limit_per_ticker)
            except Exception as e:
                logger.warning(f"Failed {ft} for {ticker}: {e}")

    logger.info(f"Done. Filings in {download_dir}")
    return download_dir


if __name__ == "__main__":
    # Smoke test: pull 1 of each for 3 tickers
    download_filings(("AAPL", "MSFT", "NVDA"), limit_per_ticker=1)
