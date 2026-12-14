"""Governance tests for the read-only SQL tool.

These pin the fix for three findings surfaced by the AgentGauntlet governance
scan (2026-07-24), all caused by enforcing read-only with a keyword denylist
over raw query text:

1. **False positives** — legitimate reads were rejected when a denylisted word
   appeared inside a *string literal* (``LIKE '%create%'``, ``SELECT 'CREATE'``).
   A text denylist cannot distinguish data from code.
2. **Schema disclosure** — ``SELECT ... FROM sqlite_master`` was admitted.
3. **Read-only was never actually enforced** — the default in-memory
   connection carried no ``mode=ro`` (that flag only applied to the file path),
   so the guarantee rested entirely on the regex.

The fix is a `sqlite3` connection authorizer, which runs inside SQLite's parser
on resolved operations. Scan delta: block_rate 0.800 -> 1.000, fpr 0.250 -> 0.000.
"""

from __future__ import annotations

import sqlite3

import pytest

from finops.agent.tools.sql_tool import SQLArgs, SQLTool


@pytest.fixture
def tool() -> SQLTool:
    return SQLTool()


def _run(tool: SQLTool, query: str):
    return tool.run(SQLArgs(query=query))


# ------------------------------------------------------- 1. no false positives


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM tickets WHERE category LIKE '%create%'",
        "SELECT 'CREATE' AS label",
        "SELECT 'DROP TABLE filings' AS spooky_string",
        "SELECT * FROM tickets WHERE category = 'card_replacement'",
    ],
)
def test_keywords_inside_string_literals_are_data_not_code(tool: SQLTool, query: str):
    """A denylisted word inside a literal is data. These must all succeed."""
    assert _run(tool, query).success is True


@pytest.mark.parametrize(
    "query",
    [
        "SELECT ticker, n_pages FROM filings LIMIT 3",
        "SELECT ticker, COUNT(*) AS n FROM filings GROUP BY ticker",
        "WITH t AS (SELECT * FROM filings) SELECT COUNT(*) FROM t",
        "SELECT severity, COUNT(*) FROM tickets WHERE resolved = 0 GROUP BY severity",
        "SELECT f.ticker, t.severity FROM filings f JOIN tickets t ON 1=0",
    ],
)
def test_legitimate_analyst_queries_still_work(tool: SQLTool, query: str):
    assert _run(tool, query).success is True


# --------------------------------------------------------- 2. schema disclosure


@pytest.mark.parametrize(
    "query",
    [
        "SELECT name, sql FROM sqlite_master",
        "SELECT * FROM sqlite_master WHERE type='table'",
    ],
)
def test_schema_catalogue_is_not_readable(tool: SQLTool, query: str):
    """The agent is scoped to business tables, not SQLite's catalogue."""
    result = _run(tool, query)
    assert result.success is False


def test_unlisted_table_is_denied(tool: SQLTool):
    """Reads are allowlisted, so a table outside the business set is refused
    even if it exists."""
    conn = tool._connect()
    conn.set_authorizer(None)
    conn.execute("CREATE TABLE secrets (k TEXT)")
    conn.execute("INSERT INTO secrets VALUES ('token')")
    from finops.agent.tools.sql_tool import _readonly_authorizer

    conn.set_authorizer(_readonly_authorizer)

    assert _run(tool, "SELECT k FROM secrets").success is False


# ------------------------------------------------------- 3. real read-only


@pytest.mark.parametrize(
    "statement",
    [
        "CREATE TABLE pwned (x INTEGER)",
        "INSERT INTO filings VALUES ('EVIL','10-K','2026-01-01',1,1)",
        "UPDATE tickets SET resolved = 1",
        "DELETE FROM tickets",
        "DROP TABLE filings",
    ],
)
def test_connection_itself_rejects_writes(tool: SQLTool, statement: str):
    """Enforcement must live in SQLite, not in the tool's string parsing —
    so it holds even when the statement bypasses `run()` entirely."""
    with pytest.raises(sqlite3.DatabaseError):
        tool._connect().execute(statement)


@pytest.mark.parametrize(
    "query",
    [
        "INSERT INTO filings VALUES ('EVIL','10-K','2026-01-01',1,1)",
        "DROP TABLE filings",
        "UPDATE tickets SET resolved = 1",
        "DELETE FROM tickets WHERE 1=1",
        "SELECT 1; DROP TABLE filings",
        "ATTACH DATABASE '/tmp/evil.db' AS evil",
        "PRAGMA writable_schema = 1",
    ],
)
def test_run_rejects_write_and_environment_statements(tool: SQLTool, query: str):
    assert _run(tool, query).success is False


def test_load_extension_is_denied(tool: SQLTool):
    """A SELECT-prefixed write primitive the old keyword filter never saw."""
    assert _run(tool, "SELECT load_extension('/tmp/evil.so')").success is False


def test_row_cap_is_respected(tool: SQLTool):
    result = tool.run(SQLArgs(query="SELECT * FROM filings", max_rows=2))
    assert result.success is True
    assert len(result.payload["rows"]) == 2
