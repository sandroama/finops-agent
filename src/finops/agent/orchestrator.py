"""Agent orchestrator — hand-rolled state machine.

The orchestrator is intentionally *simple*: a bounded loop where the LLM
either (a) emits a tool call (JSON), or (b) emits a final answer. We do not
use a heavyweight framework here because:

    1. transparency — every state transition is one line of Python, auditable
       at a glance;
    2. testability — we test the state machine without an LLM by dropping in
       a deterministic mock;
    3. portability — we keep the door open for swapping LangGraph / LlamaIndex
       in Phase 3 if it earns its keep.

Tool-call protocol (mock-friendly):

    The LLM responds with one of:
        TOOL: <name> <json args>
        FINAL: <answer text>

    The mock backend (used in tests + offline dev) implements this same
    protocol deterministically.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from finops.agent.audit_log import AuditSink, InMemoryAuditSink, make_row
from finops.agent.tools.base import Tool, ToolResult

_TOOL_RE = re.compile(r"^TOOL:\s*(?P<name>[a-z_]+)\s+(?P<args>\{.*\})\s*$", flags=re.DOTALL)
_FINAL_RE = re.compile(r"^FINAL:\s*(?P<answer>.+)$", flags=re.DOTALL)


@dataclass
class AgentStep:
    kind: str  # "tool" | "final" | "error"
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_result: ToolResult | None = None
    final_answer: str | None = None
    error: str | None = None


@dataclass
class AgentTrace:
    session_id: str
    question: str
    steps: list[AgentStep] = field(default_factory=list)
    final_answer: str | None = None
    halted_reason: str | None = None  # "final" | "max_steps" | "error"

    def as_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "question": self.question,
            "steps": [
                {
                    "kind": s.kind,
                    "tool_name": s.tool_name,
                    "tool_args": s.tool_args,
                    "tool_summary": s.tool_result.summary if s.tool_result else None,
                    "tool_success": s.tool_result.success if s.tool_result else None,
                    "final_answer": s.final_answer,
                    "error": s.error,
                }
                for s in self.steps
            ],
            "final_answer": self.final_answer,
            "halted_reason": self.halted_reason,
        }


# --------------------------------------------------------------------------- #
# A tiny deterministic agent backend so the orchestrator is testable offline
# --------------------------------------------------------------------------- #


class AgentBackend(ABC):
    """Anything that takes (system_prompt, dialog) → LLM-style text.

    Abstract base. Concrete backends (``ScriptedAgentBackend``,
    ``HeuristicAgentBackend``, and the Phase-2+ LLM backend) implement
    ``respond``. Instantiating the base directly raises ``TypeError`` so the
    contract is enforced at construction time rather than at first call.
    """

    @abstractmethod
    def respond(self, system: str, dialog: list[dict[str, str]]) -> str:
        """Return the next LLM-style text turn given the prompt + dialog."""
        ...


class ScriptedAgentBackend(AgentBackend):
    """Replays a fixed list of responses. Used by tests and the smoke script.

    Each call to ``respond`` returns the next item from ``responses``. When
    the list is exhausted, it returns the last item (so loops degrade
    gracefully).
    """

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self._idx = 0

    def respond(self, system: str, dialog: list[dict[str, str]]) -> str:
        if not self._responses:
            return "FINAL: (no scripted response)"
        i = min(self._idx, len(self._responses) - 1)
        self._idx += 1
        return self._responses[i]


class HeuristicAgentBackend(AgentBackend):
    """A tiny rule-based "agent" for offline demos.

    Routes:
        - questions mentioning SQL / count / how many / table → sql tool
        - questions mentioning report → report tool
        - everything else → doc_search → final
    """

    def __init__(self, available_tools: list[str]):
        self._tools = set(available_tools)
        self._stage = 0

    def respond(self, system: str, dialog: list[dict[str, str]]) -> str:
        last = dialog[-1]["content"].lower() if dialog else ""

        if self._stage == 0:
            self._stage = 1
            if "sql" in self._tools and any(
                k in last for k in ("how many", "count", "table", "filings", "tickets")
            ):
                return 'TOOL: sql {"query": "SELECT ticker, COUNT(*) AS n FROM filings GROUP BY ticker", "max_rows": 20}'
            if "doc_search" in self._tools:
                # Use the question itself as the query, capped
                q = last[:200].replace('"', "'")
                return f'TOOL: doc_search {{"query": "{q}", "top_k": 4}}'

        # Stage 1+: synthesize a final answer from whatever the tool produced
        return "FINAL: Based on the retrieved evidence above, the system has surfaced the most relevant documents/rows; see the trace for citations."


# --------------------------------------------------------------------------- #
# The orchestrator
# --------------------------------------------------------------------------- #


class Orchestrator:
    """Bounded ReAct-style loop.

    Args:
        backend: an ``AgentBackend``
        tools: the tool registry — name → Tool instance
        audit: an ``AuditSink``; defaults to an in-memory sink
        max_steps: hard cap on tool calls per question
    """

    def __init__(
        self,
        backend: AgentBackend,
        tools: dict[str, Tool],
        *,
        audit: AuditSink | None = None,
        max_steps: int = 4,
    ):
        self._backend = backend
        self._tools = tools
        self._audit = audit or InMemoryAuditSink()
        self._max_steps = max_steps

    @property
    def audit(self) -> AuditSink:
        return self._audit

    def run(self, question: str) -> AgentTrace:
        session_id = str(uuid.uuid4())
        trace = AgentTrace(session_id=session_id, question=question)
        dialog: list[dict[str, str]] = [{"role": "user", "content": question}]

        for step_i in range(self._max_steps + 1):
            response = self._backend.respond(self._system_prompt(), dialog).strip()
            tool_match = _TOOL_RE.match(response)
            final_match = _FINAL_RE.match(response)

            if final_match and not tool_match:
                trace.final_answer = final_match.group("answer").strip()
                trace.steps.append(AgentStep(kind="final", final_answer=trace.final_answer))
                trace.halted_reason = "final"
                return trace

            if tool_match:
                if step_i == self._max_steps:
                    trace.steps.append(AgentStep(kind="error", error="max_steps reached"))
                    trace.halted_reason = "max_steps"
                    return trace
                step = self._dispatch(tool_match, session_id)
                trace.steps.append(step)
                # Append tool output to dialog so the next response can see it
                dialog.append({"role": "assistant", "content": response})
                dialog.append(
                    {
                        "role": "tool",
                        "content": (step.tool_result.summary if step.tool_result else "")
                        + "\n"
                        + json.dumps(
                            step.tool_result.payload if step.tool_result else {}, default=str
                        )[:2000],
                    }
                )
                continue

            # Neither — treat as an error and break
            trace.steps.append(
                AgentStep(kind="error", error=f"unparseable response: {response[:200]}")
            )
            trace.halted_reason = "error"
            return trace

        trace.halted_reason = "max_steps"
        return trace

    # ----- internals

    def _system_prompt(self) -> str:
        names = ", ".join(self._tools.keys())
        return (
            "You are a financial-operations assistant. You have access to these tools:\n"
            f"  {names}\n"
            "Each turn, respond with EXACTLY ONE of:\n"
            "  TOOL: <name> <json args>\n"
            "  FINAL: <answer>\n"
            "Do not include both. Do not include extra commentary."
        )

    def _dispatch(self, match: re.Match, session_id: str) -> AgentStep:
        name = match.group("name")
        raw_args = match.group("args")
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError as e:
            return AgentStep(kind="error", tool_name=name, error=f"bad json: {e}")

        tool = self._tools.get(name)
        if tool is None:
            return AgentStep(kind="error", tool_name=name, error=f"unknown tool: {name}")

        try:
            parsed = tool.parse_args(args)
        except Exception as e:
            return AgentStep(kind="error", tool_name=name, tool_args=args, error=f"validation: {e}")

        t0 = time.perf_counter()
        try:
            result = tool.run(parsed)
        except Exception as e:  # pragma: no cover  — tools should not raise
            duration_ms = int((time.perf_counter() - t0) * 1000)
            self._audit.write(
                make_row(
                    session_id=session_id,
                    tool_name=name,
                    args=args,
                    result_summary=f"exception: {e}",
                    success=False,
                    duration_ms=duration_ms,
                )
            )
            return AgentStep(kind="error", tool_name=name, tool_args=args, error=str(e))

        duration_ms = int((time.perf_counter() - t0) * 1000)
        self._audit.write(
            make_row(
                session_id=session_id,
                tool_name=name,
                args=args,
                result_summary=result.summary,
                success=result.success,
                duration_ms=duration_ms,
            )
        )
        return AgentStep(
            kind="tool",
            tool_name=name,
            tool_args=args,
            tool_result=result,
        )


def build_default_orchestrator(
    *,
    retriever,
    backend: AgentBackend | None = None,
    audit: AuditSink | None = None,
    max_steps: int = 4,
    db_path: str | None = None,
) -> Orchestrator:
    """Convenience wiring used by the API + smoke script."""
    from finops.agent.tools.code_exec_tool import CodeExecTool
    from finops.agent.tools.doc_search_tool import DocSearchTool
    from finops.agent.tools.report_tool import ReportTool
    from finops.agent.tools.sql_tool import SQLTool

    tools: dict[str, Tool] = {
        "doc_search": DocSearchTool(retriever),
        "sql": SQLTool(db_path=db_path),
        "code_exec": CodeExecTool(),
        "report": ReportTool(),
    }
    backend = backend or HeuristicAgentBackend(list(tools.keys()))
    return Orchestrator(backend, tools, audit=audit, max_steps=max_steps)
