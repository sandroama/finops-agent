"""Security tests for the code_exec sandbox.

The tool is a numeric calculator, but it evaluates attacker-influenced strings
(an LLM can be steered by injected document text). Before hardening, the
AST validator's free-name check was dead code (`pass`) and attribute access was
allowed on any Call/Subscript result, so the classic ``__subclasses__``
dunder-walk reached live modules despite the empty ``__builtins__``:

    list().__class__.__base__.__subclasses__()[i].__init__.__globals__['sys']

These tests pin the escape shut and prove the calculator surface still works.
"""

from __future__ import annotations

import pytest

from finops.agent.tools.code_exec_tool import CodeExecArgs, CodeExecTool, _validate_ast


def _run(expr: str):
    return CodeExecTool().run(CodeExecArgs(expression=expr))


# --------------------------------------------------------------- escapes blocked


def test_dunder_walk_to_live_module_is_rejected():
    """The full historical escape: reach the real `sys` module."""
    subs = list().__class__.__base__.__subclasses__()  # noqa: SLF001 - building the attack
    idx = next(i for i, s in enumerate(subs) if getattr(s.__init__, "__globals__", None))
    expr = f"list().__class__.__base__.__subclasses__()[{idx}].__init__.__globals__['sys'].__name__"
    r = _run(expr)
    assert r.success is False
    assert "underscore" in r.summary


def test_subclasses_primitive_is_rejected():
    """Even the first hop (`.__class__`) must be blocked, not just the payload."""
    r = _run("list().__class__")
    assert r.success is False
    assert "underscore" in r.summary


def test_dunder_globals_access_rejected():
    r = _run("float.__globals__")
    assert r.success is False


def test_free_name_is_rejected_at_validation():
    """`open` was previously caught only at eval time by empty builtins; now the
    validator rejects it up front, and the message says so."""
    r = _run("open")
    assert r.success is False
    assert "not allowed" in r.summary


def test_single_leading_underscore_attr_rejected():
    """Not just dunders — any underscore-prefixed attr (defense in depth)."""
    r = _run("pd.Series([1, 2])._values")
    assert r.success is False


# --------------------------------------------------------------- calculator still works


def test_plain_arithmetic_ok():
    r = _run("(1 + 2) * 3")
    assert r.success is True
    assert "9" in r.summary


def test_numpy_ok():
    r = _run("float(np.mean([1, 2, 3, 4]))")
    assert r.success is True
    assert "2.5" in r.summary


def test_pandas_method_chain_ok():
    r = _run("float(pd.Series([10, 20, 30]).median())")
    assert r.success is True
    assert "20" in r.summary


def test_comprehension_bound_name_ok():
    """Comprehension targets are locally bound — must not trip the free-name rule."""
    r = _run("sum([x * x for x in range(4)])")
    assert r.success is True
    assert "14" in r.summary


def test_lambda_arg_name_ok():
    r = _run("sorted([3, 1, 2], key=lambda v: -v)")
    assert r.success is True
    assert "3" in r.summary


def test_math_and_statistics_ok():
    assert _run("round(math.sqrt(2), 3)").success is True
    assert _run("statistics.median([1, 3, 2])").success is True


# --------------------------------------------------------------- I/O through pd / np

# The tool description says "no I/O", but pandas and numpy carry file readers,
# writers and evaluators that the whitelist exposed (round 7 finding).
_IO_ESCAPES = [
    "pd.read_csv('/etc/passwd')",
    "pd.read_pickle('/tmp/x.pkl')",
    "pd.read_html('http://example.com')",
    "pd.read_parquet('/tmp/x.parquet')",
    "pd.DataFrame({'a': [1]}).to_csv('/tmp/out.csv')",
    "pd.DataFrame({'a': [1]}).to_pickle('/tmp/out.pkl')",
    "pd.eval('1+1')",
    "pd.DataFrame({'a': [1]}).query('a > 0', engine='python')",
    "pd.io.common.get_handle('/etc/passwd', 'r')",
    "pd.ExcelFile('/tmp/x.xlsx')",
    "pd.HDFStore('/tmp/x.h5')",
    "np.fromfile('/etc/passwd', dtype='uint8')",
    "np.load('/tmp/x.npy')",
    "np.save('/tmp/x.npy', np.zeros(1))",
    "np.savetxt('/tmp/x.txt', np.zeros(1))",
    "np.loadtxt('/tmp/x.txt')",
    "np.memmap('/etc/passwd', dtype='uint8', mode='r')",
    "np.DataSource().open('/etc/passwd')",
    "np.zeros(1).tofile('/tmp/x.bin')",
    "sorted(['/etc/passwd'], key=pd.read_csv)",  # non-call reference, invoked by sorted
    "exec('1')",
    "compile('1', 'x', 'eval')",
    "__import__('os')",
    "getattr(pd, 'read_csv')('/etc/passwd')",
    "setattr(pd, 'x', 1)",
    "delattr(pd, 'x')",
    "vars(pd)",
    "globals()",
    "locals()",
]


@pytest.mark.parametrize("expr", _IO_ESCAPES)
def test_io_primitive_is_rejected_at_validation(expr):
    r = _run(expr)
    assert r.success is False, expr
    assert r.summary.startswith("rejected:"), r.summary


_LEGIT_DATAFRAME_OPS = [
    "float((pd.Series([1, 2, 3]) * 2).sum())",
    "float((-pd.Series([1, 2, 3])).sum())",
    "pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]}).shape",
    "int(pd.DataFrame({'a': [1, 2], 'b': [3, 4]})['a'].mul(2).sum())",
    "float(pd.DataFrame({'k': ['x', 'x', 'y'], 'v': [1, 2, 3]}).groupby('k')['v'].sum().max())",
    "len(pd.merge(pd.DataFrame({'k': [1, 2]}), pd.DataFrame({'k': [2, 3]}), on='k'))",
    "float(np.dot(np.array([1, 2]), np.array([3, 4])))",
]


@pytest.mark.parametrize("expr", _LEGIT_DATAFRAME_OPS)
def test_dataframe_construction_arithmetic_groupby_merge_ok(expr):
    r = _run(expr)
    assert r.success is True, (expr, r.summary)


@pytest.mark.parametrize(
    "expr",
    [
        "(pd.Series([1]) * 2).to_csv('/tmp/out.csv')",
        "(np.array([1]) + 2).__class__",
        "(pd.read_csv('/tmp/input.csv') * 2).sum()",
        "(-getattr(pd, 'read_csv')('/tmp/input.csv')).sum()",
    ],
)
def test_arithmetic_does_not_hide_disallowed_members(expr):
    # Validator only: adversarial expressions must never be evaluated.
    with pytest.raises(ValueError):
        _validate_ast(expr)
