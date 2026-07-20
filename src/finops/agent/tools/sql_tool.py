"""Tool: sql.

Runs a *read-only* SQL query against an in-process SQLite database. Used to
let the agent answer questions like "how many AAPL filings are in scope?"
without us giving it write access.

Safety:
    * SQLite opened read-only via ``mode=ro``.
    * Only ``SELECT`` / ``WITH`` statements allowed; the parser rejects
      anything else (no DDL, no DML, no semicolons in user queries).
    * Result rows capped to ``max_rows`` (default 200) so the agent can't
      blow up its own context window.

For Phase 1 the database is seeded with a synthetic ``filings`` table so the
demo works offline; production wiring (Postgres, role-based grants) goes in
Phase 4.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from finops.agent.tools.base import Tool, ToolResult

_READ_ONLY_RE = re.compile(r"^\s*(SELECT|WITH)\b", flags=re.IGNORECASE)
_FORBIDDEN_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|PRAGMA|ATTACH|DETACH|"
    r"VACUUM|REINDEX|TRUNCATE|GRANT|REVOKE)\b",
    flags=re.IGNORECASE,
)


class SQLArgs(BaseModel):
    query: str = Field(..., description="A read-only SQL query (SELECT or WITH only).")
    max_rows: int = Field(50, ge=1, le=500)


class SQLTool(Tool):
    name = "sql"
    description = "Run a read-only SQL query against the operational filings database."
    args_schema = SQLArgs

    def __init__(self, db_path: Path | str | None = None):
        """If no db_path given, an in-memory DB is seeded from synthetic rows."""
        self._db_path = Path(db_path) if db_path else None
        if self._db_path is None:
            self._memory_conn = sqlite3.connect(":memory:")
            _seed_demo_db(self._memory_conn)
        else:
            self._memory_conn = None

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        # Real path → read-only URI
        uri = f"file:{self._db_path}?mode=ro"
        return sqlite3.connect(uri, uri=True)

    def run(self, args: BaseModel) -> ToolResult:
        a = SQLArgs.model_validate(args.model_dump() if isinstance(args, BaseModel) else args)
        q = a.query.strip().rstrip(";")
        if not _READ_ONLY_RE.match(q):
            return ToolResult(False, "rejected: only SELECT/WITH queries allowed", {"query": q})
        if _FORBIDDEN_RE.search(q):
            return ToolResult(False, "rejected: forbidden keyword in query", {"query": q})
        if ";" in q:
            return ToolResult(False, "rejected: multi-statement queries not allowed", {"query": q})

        try:
            conn = self._connect()
            with closing(conn.cursor()) as cur:
                cur.execute(q)
                cols = [d[0] for d in cur.description] if cur.description else []
                rows = cur.fetchmany(a.max_rows)
        except sqlite3.Error as e:
            return ToolResult(False, f"sqlite error: {e}", {"query": q, "error": str(e)})

        out_rows: list[dict[str, Any]] = [dict(zip(cols, r, strict=True)) for r in rows]
        summary = f"{len(out_rows)} row(s)"
        return ToolResult(True, summary, {"columns": cols, "rows": out_rows})


def _seed_demo_db(conn: sqlite3.Connection) -> None:
    """Populate a synthetic filings table for the demo."""
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE filings (
            ticker        TEXT NOT NULL,
            filing_type   TEXT NOT NULL,
            period_end    TEXT NOT NULL,
            n_pages       INTEGER NOT NULL,
            n_signals     INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX idx_filings_ticker ON filings(ticker);

        INSERT INTO filings VALUES
            ('AAPL',  '10-K', '2024-09-30', 102, 14),
            ('AAPL',  '10-Q', '2024-12-31',  47, 6),
            ('MSFT',  '10-K', '2024-06-30', 116, 11),
            ('MSFT',  '10-Q', '2024-09-30',  38, 4),
            ('NVDA',  '10-K', '2024-01-31',  84, 9),
            ('NVDA',  '10-Q', '2024-04-30',  41, 5),
            ('GOOGL', '10-K', '2024-12-31',  98, 7),
            ('META',  '10-K', '2024-12-31',  92, 5),
            ('AMZN',  '10-K', '2024-12-31', 110, 8),
            ('JPM',   '10-K', '2024-12-31', 124, 12);

        CREATE TABLE tickets (
            ticket_id  TEXT PRIMARY KEY,
            category   TEXT NOT NULL,
            severity   TEXT NOT NULL,
            opened_at  TEXT NOT NULL,
            resolved   INTEGER NOT NULL DEFAULT 0
        );
        INSERT INTO tickets VALUES
            ('T0001', 'disputed_transaction', 'high',   '2026-04-21', 0),
            ('T0002', 'fee_inquiry',          'low',    '2026-04-22', 1),
            ('T0003', 'fraud_alert',          'high',   '2026-04-23', 0),
            ('T0004', 'card_replacement',     'medium', '2026-04-24', 1),
            ('T0005', 'disputed_transaction', 'high',   '2026-04-25', 0);
        """
    )
    conn.commit()
