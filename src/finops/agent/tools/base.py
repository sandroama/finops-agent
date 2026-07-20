"""Common base for agent tools.

Each tool implements:

    name        -- snake_case identifier the orchestrator dispatches by
    description -- one-line natural-language summary the LLM sees
    args_schema -- Pydantic model describing accepted arguments
    run         -- pure-ish function that does the work

Why a Pydantic args schema? It makes prompt-formatting + validation trivial
(JSON-mode LLMs produce schema-conformant args), it gives us a free
``.model_validate()`` boundary in the orchestrator, and it lets the
``/v1/agent`` endpoint surface the schema for clients.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


@dataclass(frozen=True)
class ToolResult:
    """What every tool returns."""

    success: bool
    summary: str  # short, human-readable
    payload: dict[str, Any]  # structured detail for the agent + audit log


class Tool(ABC):
    name: str
    description: str
    args_schema: type[BaseModel]

    @abstractmethod
    def run(self, args: BaseModel) -> ToolResult:
        """Execute the tool. Must not raise on expected errors — return ``success=False``."""

    # ----- ergonomics

    def parse_args(self, raw: dict[str, Any]) -> BaseModel:
        """Validate raw args dict against the schema."""
        return self.args_schema.model_validate(raw)

    @classmethod
    def manifest(cls) -> dict[str, Any]:
        """Compact metadata for `/v1/agent/tools` listing."""
        schema = cls.args_schema.model_json_schema() if cls.args_schema else {}
        return {
            "name": cls.name,
            "description": cls.description,
            "args_schema": schema,
        }
