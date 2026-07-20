"""Audit log for agent tool calls.

Every tool invocation produces one append-only row. The default backend is an
in-memory list; a Postgres / SQLite backend is a drop-in implementation of
``AuditSink``. For Phase 1 the in-memory variant is sufficient and is what
tests exercise.

The audit row is the *only* place where tool results, args, and authorization
status get persisted. For enterprise framing (IBM / JPMC), this is the
artifact that lets a compliance team reconstruct what the agent did and why.
"""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AuditRow:
    """One row in the audit log."""

    audit_id: str
    timestamp_iso: str
    session_id: str
    tool_name: str
    args_json: str
    result_summary: str
    success: bool
    duration_ms: int
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class AuditSink(ABC):
    """Append-only sink interface."""

    @abstractmethod
    def write(self, row: AuditRow) -> None: ...

    @abstractmethod
    def read_all(self) -> list[AuditRow]: ...


class InMemoryAuditSink(AuditSink):
    """In-memory audit sink. Fine for tests + dev demos."""

    def __init__(self) -> None:
        self._rows: list[AuditRow] = []

    def write(self, row: AuditRow) -> None:
        self._rows.append(row)

    def read_all(self) -> list[AuditRow]:
        return list(self._rows)

    def __len__(self) -> int:
        return len(self._rows)


class JSONLAuditSink(AuditSink):
    """Append rows as one-JSON-per-line. Good for local replay."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, row: AuditRow) -> None:
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row.as_dict()) + "\n")

    def read_all(self) -> list[AuditRow]:
        if not self._path.exists():
            return []
        rows: list[AuditRow] = []
        with self._path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(AuditRow(**json.loads(line)))
        return rows


def make_row(
    *,
    session_id: str,
    tool_name: str,
    args: dict[str, Any],
    result_summary: str,
    success: bool,
    duration_ms: int,
    extra: dict[str, Any] | None = None,
) -> AuditRow:
    """Convenience factory that fills timestamp + audit_id."""
    return AuditRow(
        audit_id=str(uuid.uuid4()),
        timestamp_iso=datetime.now(UTC).isoformat(),
        session_id=session_id,
        tool_name=tool_name,
        args_json=json.dumps(args, default=str),
        result_summary=result_summary[:1000],
        success=success,
        duration_ms=duration_ms,
        extra=dict(extra or {}),
    )
