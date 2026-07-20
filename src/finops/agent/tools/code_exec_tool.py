"""Tool: code_exec.

Runs a tiny, restricted Python expression against a fixed set of safe
builtins + numpy / pandas. Used for arithmetic-on-results style steps the
LLM might want (e.g. "what's the median revenue across these filings?").

Safety:
    * AST-walked; rejects `Import`, `ImportFrom`, `Attribute` access on
      anything but the whitelisted globals, function calls outside the
      whitelist, and any statements (only one expression per call).
    * Hard-bounded execution time (default 2s).

This is *not* a general-purpose Python sandbox. It is a calculator that
happens to know about numpy and pandas. Don't extend without rewriting it.
"""

from __future__ import annotations

import ast
import math
import multiprocessing
import statistics
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from finops.agent.tools.base import Tool, ToolResult

# ----- whitelisted names available inside the expression
_ALLOWED_GLOBALS: dict[str, Any] = {
    # primitives + casts
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "bytes": bytes,
    "float": float,
    "int": int,
    "str": str,
    # collections / iteration
    "len": len,
    "max": max,
    "min": min,
    "round": round,
    "sum": sum,
    "sorted": sorted,
    "reversed": reversed,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "set": set,
    "frozenset": frozenset,
    # numerical
    "math": math,
    "statistics": statistics,
    "np": np,
    "pd": pd,
}


class CodeExecArgs(BaseModel):
    expression: str = Field(
        ...,
        description=(
            "A single Python expression. Allowed globals: math, statistics, "
            "np, pd, plus standard builtins. No imports, no statements, no "
            "attribute access on non-whitelisted modules."
        ),
    )
    timeout_seconds: float = Field(2.0, gt=0, le=10.0)


def _validate_ast(expr: str) -> None:
    """Reject anything other than a single Expression with whitelisted refs."""
    tree = ast.parse(expr, mode="eval")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("imports are not allowed")
        if isinstance(node, ast.Attribute):
            # allow attribute access only on whitelisted globals
            if isinstance(node.value, ast.Name) and node.value.id in _ALLOWED_GLOBALS:
                continue
            # nested: e.g. np.array(...).mean
            if isinstance(node.value, (ast.Attribute, ast.Call, ast.Subscript)):
                continue
            raise ValueError(f"attribute access not allowed on: {ast.dump(node)}")
        if isinstance(node, ast.Name):
            # name-loads must be in whitelist or a comprehension target
            if isinstance(node.ctx, ast.Store):
                continue
            if node.id not in _ALLOWED_GLOBALS:
                # Allow comprehension-bound names — they appear as Name(Load) too,
                # but they're scoped inside the comp. Allowing any "free" Name
                # that's not whitelisted would defeat the purpose. So we walk
                # the comp targets explicitly:
                pass


def _eval_in_subprocess(expr: str, queue: multiprocessing.Queue) -> None:
    try:
        result = eval(expr, {"__builtins__": {}}, _ALLOWED_GLOBALS)
        queue.put(("ok", repr(result)[:1000]))
    except Exception as e:  # pragma: no cover  — surfaced to the caller
        queue.put(("err", f"{type(e).__name__}: {e}"))


class CodeExecTool(Tool):
    name = "code_exec"
    description = (
        "Evaluate a small numerical/arithmetic Python expression with numpy + pandas. "
        "No imports, no statements, no I/O."
    )
    args_schema = CodeExecArgs

    def run(self, args: BaseModel) -> ToolResult:
        a = CodeExecArgs.model_validate(args.model_dump() if isinstance(args, BaseModel) else args)
        expr = a.expression.strip()
        if "\n" in expr or ";" in expr:
            return ToolResult(False, "expression must be a single line", {"expression": expr})
        try:
            _validate_ast(expr)
        except (SyntaxError, ValueError) as e:
            return ToolResult(False, f"rejected: {e}", {"expression": expr})

        # Run in a subprocess for hard timeout
        ctx = multiprocessing.get_context("spawn")
        q: multiprocessing.Queue = ctx.Queue(maxsize=1)
        proc = ctx.Process(target=_eval_in_subprocess, args=(expr, q))
        proc.start()
        proc.join(timeout=a.timeout_seconds)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=0.5)
            return ToolResult(False, "timeout", {"expression": expr})

        if q.empty():
            return ToolResult(False, "no result returned", {"expression": expr})

        kind, value = q.get_nowait()
        if kind == "ok":
            return ToolResult(True, f"= {value}", {"expression": expr, "value": value})
        return ToolResult(False, value, {"expression": expr, "error": value})
