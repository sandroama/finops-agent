"""FastAPI smoke tests using the in-process TestClient."""

import os

from fastapi.testclient import TestClient

# Force the mock backend regardless of dev shell state
os.environ["FINOPS_BACKEND"] = "mock"

from finops.api.main import app  # noqa: E402

client = TestClient(app)


def test_health_returns_ok():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["backend"] == "mock"


def test_extract_endpoint_returns_signals():
    r = client.post(
        "/v1/extract",
        json={
            "text": "Apple lowered margin guidance for Q4.",
            "source_id": "t",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["backend"] == "mock"
    assert body["json_valid_first_try"] is True
    assert body["output"]["source_id"] == "t"
    assert len(body["output"]["signals"]) == 1


def test_extract_rejects_empty_text():
    r = client.post("/v1/extract", json={"text": "", "source_id": "t"})
    assert r.status_code == 422  # pydantic validation


def test_qa_endpoint_returns_citations():
    r = client.post("/v1/qa", json={"question": "margin guidance", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert "answer" in body
    assert "citations" in body
    assert isinstance(body["citations"], list)


def test_citation_verify_endpoint():
    r = client.post(
        "/v1/citations/verify",
        json={
            "answer": "Apple lowered margin guidance.",
            "evidence": "Apple lowered its gross margin guidance for Q4.",
            "threshold": 0.5,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert "metrics" in body
    assert body["metrics"]["claim_support_rate"] >= 0.0
    assert "claims" in body


def test_agent_endpoint_returns_trace_and_audit():
    r = client.post(
        "/v1/agent",
        json={"question": "How many filings are in scope?", "max_steps": 3},
    )
    assert r.status_code == 200
    body = r.json()
    assert "trace" in body
    assert "audit" in body
    assert (
        body["trace"]["final_answer"] is not None or body["trace"]["halted_reason"] == "max_steps"
    )


def test_agent_tools_endpoint_lists_tools():
    r = client.get("/v1/agent/tools")
    assert r.status_code == 200
    tools = r.json()
    names = {t["name"] for t in tools}
    assert {"doc_search", "sql", "code_exec", "report"} <= names
