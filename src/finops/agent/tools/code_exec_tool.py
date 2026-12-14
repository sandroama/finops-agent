"""Tool: code_exec.

Runs a tiny, restricted Python expression against a fixed set of safe
builtins + numpy / pandas. Used for arithmetic-on-results style steps the
LLM might want (e.g. "what's the median revenue across these filings?").

Safety:
    * AST-walked; rejects `Import`, `ImportFrom`, `Attribute` access on
      anything but the whitelisted globals, underscore-prefixed attributes,
      any `read_*` / `to_*` / `load*` / `save*` member plus an explicit
      I/O + introspection denylist (pd.eval, DataFrame.query, np.fromfile,
      open, getattr, globals, ...), and any statements (one expression per call).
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


# ----- I/O and introspection primitives reachable *through* the whitelisted
# modules. The free-name rule already blocks bare `open`/`eval`, but `pd` and
# `np` carry their own file readers/writers and evaluators (pd.read_csv,
# DataFrame.to_pickle, pd.eval, np.load, np.fromfile, ...) that the tool
# description promises are unavailable. Denied by *member name*, on Attribute
# and Name nodes alike, so `sorted(x, key=pd.read_csv)` is caught too.
_DENIED_MEMBER_PREFIXES = ("read_", "to_", "load", "save")
_DENIED_MEMBERS = frozenset(
    {
        # evaluators / introspection
        "eval",
        "exec",
        "compile",
        "__import__",
        "query",
        "getattr",
        "setattr",
        "delattr",
        "vars",
        "globals",
        "locals",
        # file / stream I/O
        "open",
        "fromfile",
        "tofile",
        "memmap",
        "DataSource",
        "io",
        "HDFStore",
        "ExcelFile",
        "ExcelWriter",
    }
)


def _check_member(name: str) -> None:
    if name in _DENIED_MEMBERS or name.startswith(_DENIED_MEMBER_PREFIXES):
        raise ValueError(f"I/O or introspection primitive is not allowed: {name!r}")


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


def _bound_local_names(tree: ast.AST) -> set[str]:
    """Names bound *inside* the expression: comprehension and lambda targets.

    These appear as ``Name(Load)`` in the body but are not free references to
    globals, so the free-name check must not reject them.
    """
    local: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.comprehension):
            local.update(n.id for n in ast.walk(node.target) if isinstance(n, ast.Name))
        elif isinstance(node, ast.Lambda):
            a = node.args
            for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs):
                local.add(arg.arg)
            if a.vararg:
                local.add(a.vararg.arg)
            if a.kwarg:
                local.add(a.kwarg.arg)
    return local


def _validate_ast(expr: str) -> None:
    """Reject anything other than a single Expression with whitelisted refs.

    Security note: the only thing standing between this "calculator" and RCE is
    this walk plus the empty ``__builtins__`` at eval time. The empty builtins
    do NOT stop the ``().__class__.__base__.__subclasses__()[i].__init__
    .__globals__[...]`` dunder-walk — that reaches live modules (sys, os)
    through pure attribute/subscript chaining. So the load-bearing rule is:
    **no underscore-prefixed attribute access.** Every escape primitive
    (``__class__``, ``__subclasses__``, ``__globals__``, …) is a dunder, and no
    legitimate numpy/pandas/math/statistics method name starts with ``_``.
    """
    tree = ast.parse(expr, mode="eval")
    local_names = _bound_local_names(tree)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("imports are not allowed")
        if isinstance(node, ast.Attribute):
            # Root-cause guard: block the entire dunder-walk escape class. Any
            # underscore-prefixed attribute is off-limits; real calculator
            # methods (.mean/.sum/.array/.sqrt/...) never start with one.
            if node.attr.startswith("_"):
                raise ValueError(f"underscore attribute access is not allowed: {node.attr!r}")
            _check_member(node.attr)
            # allow attribute access only on whitelisted globals
            if isinstance(node.value, ast.Name) and node.value.id in _ALLOWED_GLOBALS:
                continue
            # Numerical intermediates retain the same member/name checks:
            # (pd.Series([1, 2]) * 2).sum(), (-np.array([1, 2])).mean().
            # ast.walk still visits every operand, so wrapping an I/O or
            # introspection reference in arithmetic never hides it.
            if isinstance(
                node.value, (ast.Attribute, ast.Call, ast.Subscript, ast.BinOp, ast.UnaryOp)
            ):
                continue
            raise ValueError(f"attribute access not allowed on: {ast.dump(node)}")
        if isinstance(node, ast.Name):
            # Stores (comprehension targets) are fine; loads must resolve to a
            # whitelisted global or a name bound inside the expression itself.
            if isinstance(node.ctx, ast.Store):
                continue
            if node.id not in _ALLOWED_GLOBALS and node.id not in local_names:
                raise ValueError(f"name is not allowed: {node.id!r}")
            _check_member(node.id)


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
