"""Tests for the orchestrator + audit log."""

import json

from finops.agent.audit_log import InMemoryAuditSink
from finops.agent.orchestrator import (
    HeuristicAgentBackend,
    Orchestrator,
    ScriptedAgentBackend,
)
from finops.agent.tools.code_exec_tool import CodeExecTool
from finops.agent.tools.doc_search_tool import DocSearchTool
from finops.agent.tools.report_tool import ReportTool
from finops.agent.tools.sql_tool import SQLTool
from finops.ingestion.chunker import chunk_text
from finops.retrieval.bm25_baseline import BM25Retriever


def _build_orchestrator(backend) -> Orchestrator:
    chunks = chunk_text(
        "Apple lowered margin guidance for Q4 due to elevated input costs.",
        source_id="AAPL_demo",
    )
    retriever = BM25Retriever.from_chunks(chunks)
    tools = {
        "doc_search": DocSearchTool(retriever),
        "sql": SQLTool(),
        "code_exec": CodeExecTool(),
        "report": ReportTool(),
    }
    return Orchestrator(backend, tools, audit=InMemoryAuditSink(), max_steps=3)


def test_orchestrator_final_only():
    """Backend that just emits FINAL — orchestrator returns it directly."""
    backend = ScriptedAgentBackend(["FINAL: It is 42."])
    orch = _build_orchestrator(backend)
    trace = orch.run("What is the answer?")
    assert trace.final_answer == "It is 42."
    assert trace.halted_reason == "final"
    assert len(trace.steps) == 1
    assert trace.steps[0].kind == "final"
    assert len(orch.audit.read_all()) == 0  # no tools were called


def test_orchestrator_tool_then_final():
    backend = ScriptedAgentBackend(
        [
            'TOOL: doc_search {"query": "margin guidance", "top_k": 1}',
            "FINAL: Apple lowered guidance.",
        ]
    )
    orch = _build_orchestrator(backend)
    trace = orch.run("Tell me about Apple's margins.")
    assert trace.final_answer == "Apple lowered guidance."
    assert any(s.kind == "tool" and s.tool_name == "doc_search" for s in trace.steps)
    audit = orch.audit.read_all()
    assert len(audit) == 1
    assert audit[0].tool_name == "doc_search"
    assert audit[0].success
    # arg roundtrip
    assert json.loads(audit[0].args_json)["query"] == "margin guidance"


def test_orchestrator_unknown_tool_is_an_error_step():
    backend = ScriptedAgentBackend(['TOOL: nonexistent {"x": 1}', "FINAL: bye"])
    orch = _build_orchestrator(backend)
    trace = orch.run("?")
    assert any(s.kind == "error" for s in trace.steps)


def test_orchestrator_max_steps_cap():
    backend = ScriptedAgentBackend(
        [
            'TOOL: code_exec {"expression": "1 + 1"}',
            'TOOL: code_exec {"expression": "1 + 1"}',
            'TOOL: code_exec {"expression": "1 + 1"}',
            'TOOL: code_exec {"expression": "1 + 1"}',
        ]
    )
    orch = _build_orchestrator(backend)
    trace = orch.run("loop?")
    assert trace.halted_reason in ("max_steps", "error")


def test_heuristic_backend_runs_end_to_end():
    backend = HeuristicAgentBackend(["doc_search", "sql", "code_exec", "report"])
    orch = _build_orchestrator(backend)
    trace = orch.run("How many filings are in scope?")
    assert trace.final_answer is not None
    # Should have called sql for "how many"
    assert any(s.kind == "tool" and s.tool_name == "sql" for s in trace.steps)
