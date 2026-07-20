"""Tests for individual agent tools — fast, hermetic, deterministic."""

from finops.agent.tools.code_exec_tool import CodeExecArgs, CodeExecTool
from finops.agent.tools.doc_search_tool import DocSearchArgs, DocSearchTool
from finops.agent.tools.report_tool import ReportArgs, ReportSection, ReportTool
from finops.agent.tools.sql_tool import SQLArgs, SQLTool
from finops.ingestion.chunker import chunk_text
from finops.retrieval.bm25_baseline import BM25Retriever

# ----- doc_search -----------------------------------------------------------


def test_doc_search_returns_hits():
    chunks = chunk_text("Apple lowered margin guidance.", source_id="AAPL_demo")
    retriever = BM25Retriever.from_chunks(chunks)
    tool = DocSearchTool(retriever)
    result = tool.run(DocSearchArgs(query="margin", top_k=1))
    assert result.success
    assert result.payload["hits"]
    assert result.payload["hits"][0]["source_id"] == "AAPL_demo"


# ----- sql -----------------------------------------------------------------


def test_sql_select_works():
    tool = SQLTool()
    result = tool.run(SQLArgs(query="SELECT ticker, COUNT(*) AS n FROM filings GROUP BY ticker"))
    assert result.success
    assert "ticker" in result.payload["columns"]
    assert any(row["ticker"] == "AAPL" for row in result.payload["rows"])


def test_sql_rejects_write():
    tool = SQLTool()
    bad_queries = [
        "DROP TABLE filings",
        "DELETE FROM filings",
        "INSERT INTO filings VALUES ('X','10-K','2024',1,1)",
        "UPDATE filings SET n_pages=0",
        "SELECT 1; DROP TABLE filings",
    ]
    for q in bad_queries:
        result = tool.run(SQLArgs(query=q))
        assert result.success is False, q


# ----- code_exec -----------------------------------------------------------


def test_code_exec_arithmetic():
    tool = CodeExecTool()
    result = tool.run(CodeExecArgs(expression="(1 + 2) * 3"))
    assert result.success
    assert "9" in result.payload["value"]


def test_code_exec_uses_numpy():
    tool = CodeExecTool()
    result = tool.run(CodeExecArgs(expression="float(np.mean([1, 2, 3, 4]))"))
    assert result.success
    assert result.payload["value"].startswith("2.5")


def test_code_exec_rejects_imports():
    tool = CodeExecTool()
    result = tool.run(CodeExecArgs(expression="__import__('os').system('echo hi')"))
    assert result.success is False


def test_code_exec_rejects_multistatement():
    tool = CodeExecTool()
    result = tool.run(CodeExecArgs(expression="1 + 2; 3 + 4"))
    assert result.success is False


# ----- report --------------------------------------------------------------


def test_report_renders_html():
    tool = ReportTool()
    args = ReportArgs(
        title="Q4 ops review",
        summary="Synthesis of latest filings + ops tickets.",
        sections=[
            ReportSection(heading="Filings", body_md="3 new filings ingested this week."),
        ],
        findings=["AAPL margin pressure persists.", "MSFT raised guidance."],
    )
    result = tool.run(args)
    assert result.success
    html = result.payload["html"]
    assert "<h1>Q4 ops review</h1>" in html
    assert "AAPL margin pressure persists." in html
    assert "<h2>Key findings</h2>" in html
