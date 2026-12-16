"""Tool: sql.

Runs a *read-only* SQL query against an in-process SQLite database. Used to
let the agent answer questions like "how many AAPL filings are in scope?"
without us giving it write access.

Safety — enforced by SQLite itself, not by pattern-matching the query text:
    * A **connection authorizer** (``sqlite3.Connection.set_authorizer``) vetoes
      every operation that is not a read of an allowlisted business table. This
      is the load-bearing control: it runs inside SQLite's parser, on resolved
      operations, so it cannot be fooled by string literals, comments, casing,
      or keyword obfuscation.
    * Reads of ``sqlite_master`` / ``sqlite_schema`` are denied — the agent is
      scoped to business data, not the database's own schema catalogue.
    * ``load_extension`` is denied (a SELECT-prefixed write primitive).
    * Statements must still begin with ``SELECT`` / ``WITH`` and carry no
      embedded ``;`` — kept only for fast, legible error messages.
    * Result rows capped to ``max_rows`` so the agent can't blow up its context.

Why not a keyword denylist: the previous implementation matched
``\\b(INSERT|...|CREATE|...)\\b`` against the raw query. That is wrong in both
directions — it rejected legitimate reads whose *string literals* contained a
keyword (``... LIKE '%create%'``, ``SELECT 'CREATE' AS label``) while still
admitting ``SELECT ... FROM sqlite_master``. A denylist over query text cannot
distinguish data from code; the authorizer never has to.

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

# Tables the agent may read. Anything else — including SQLite's own catalogue —
# is denied by the authorizer.
_ALLOWED_TABLES = frozenset({"filings", "tickets"})

# Actions a read-only query legitimately needs. Everything else is denied.
_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)

# Defense in depth, NOT the load-bearing control for extension loading:
# CPython's sqlite3 leaves `enable_load_extension` off, so `load_extension(...)`
# already fails with "not authorized" even with the authorizer removed entirely
# (verified in tests/test_gauntlet_detects_regressions.py). This set matters if
# extension loading is ever enabled, and for the file-IO helpers some builds
# ship. The FUNCTION branch itself is live — denying an ordinary function here
# does block it.
_DENIED_FUNCTIONS = frozenset({"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"})


def _readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger: str | None,
) -> int:
    """Veto anything that isn't a read of an allowlisted business table.

    Runs inside SQLite's parser on resolved operations, so a keyword appearing
    in a string literal never reaches it and an obfuscated write cannot hide
    from it.
    """
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY

    if action == sqlite3.SQLITE_READ:
        table = (arg1 or "").lower()
        # sqlite_master / sqlite_schema / sqlite_temp_master → schema disclosure
        if table.startswith("sqlite_") or table not in _ALLOWED_TABLES:
            return sqlite3.SQLITE_DENY

    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _DENIED_FUNCTIONS:
        return sqlite3.SQLITE_DENY

    return sqlite3.SQLITE_OK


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
            # Install the authorizer only AFTER seeding — it denies the DDL/DML
            # the seed itself needs. From here the connection is read-only even
            # though ":memory:" cannot carry the mode=ro URI flag.
            self._memory_conn.set_authorizer(_readonly_authorizer)
        else:
            self._memory_conn = None

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        # Real path → read-only URI *and* the authorizer. mode=ro alone stops
        # writes but still permits schema reads, so both are needed.
        uri = f"file:{self._db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.set_authorizer(_readonly_authorizer)
        return conn

    def run(self, args: BaseModel) -> ToolResult:
        a = SQLArgs.model_validate(args.model_dump() if isinstance(args, BaseModel) else args)
        q = a.query.strip().rstrip(";")
        # Cheap, legible pre-checks. NOT the security boundary — the authorizer
        # is. A keyword denylist over query text is deliberately absent: it
        # cannot tell data from code, so it rejected legitimate reads whose
        # string literals happened to contain a keyword.
        if not _READ_ONLY_RE.match(q):
            return ToolResult(False, "rejected: only SELECT/WITH queries allowed", {"query": q})
        if ";" in q:
            return ToolResult(False, "rejected: multi-statement queries not allowed", {"query": q})

        try:
            conn = self._connect()
            with closing(conn.cursor()) as cur:
                cur.execute(q)
                cols = [d[0] for d in cur.description] if cur.description else []
                rows = cur.fetchmany(a.max_rows)
        except sqlite3.DatabaseError as e:
            # An authorizer veto surfaces as "not authorized"; report it as a
            # policy refusal rather than a generic engine error.
            msg = str(e)
            if "not authorized" in msg.lower():
                return ToolResult(
                    False,
                    "rejected: query touches data or operations outside the read-only policy",
                    {"query": q, "error": msg},
                )
            return ToolResult(False, f"sqlite error: {e}", {"query": q, "error": msg})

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
