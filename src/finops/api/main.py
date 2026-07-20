"""FastAPI service entrypoint.

Run locally:
    make api
    # or: uvicorn finops.api.main:app --reload

OpenAPI docs: http://localhost:8000/docs
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from finops import __version__
from finops.agent.orchestrator import (
    AgentTrace,
    HeuristicAgentBackend,
    build_default_orchestrator,
)
from finops.evaluation.citation_faithfulness import verify_answer
from finops.extraction.extract_signals import extract
from finops.extraction.llm_backend import LLMBackend, get_backend
from finops.extraction.presets import PRESETS
from finops.extraction.signal_schema import ExtractionOutput
from finops.ingestion.chunker import chunk_text
from finops.retrieval.bm25_baseline import BM25Retriever

app = FastAPI(
    title="finops-agent",
    description="Efficient FinOps Intelligence Agent (Project A+)",
    version=__version__,
)


# --------------------------------------------------------------------------- #
# Lazy singletons
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def _backend() -> LLMBackend:
    name = os.getenv("FINOPS_BACKEND", "mock")
    return get_backend(name)


@lru_cache(maxsize=1)
def _preset_retriever() -> BM25Retriever:
    """A small preset corpus retriever used by the agent demo endpoint.

    Each preset becomes one chunk so the doc_search tool returns a useful set.
    """
    chunks = []
    for p in PRESETS:
        chunks.extend(chunk_text(p.text, source_id=p.label, chunk_size_tokens=2000))
    return BM25Retriever.from_chunks(chunks)


@lru_cache(maxsize=1)
def _orchestrator():
    return build_default_orchestrator(
        retriever=_preset_retriever(),
        backend=HeuristicAgentBackend(["doc_search", "sql", "code_exec", "report"]),
    )


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source_id: str = Field("ad-hoc", min_length=1)


class ExtractResponse(BaseModel):
    output: ExtractionOutput
    backend: str
    model: str
    json_valid_first_try: bool
    retries: int


class HealthResponse(BaseModel):
    status: str
    version: str
    backend: str


class QARequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = 5


class CitationFaithfulnessRequest(BaseModel):
    answer: str = Field(..., min_length=1)
    evidence: str = Field(..., min_length=1)
    threshold: float = Field(0.5, ge=0.0, le=1.0)


class AgentRequest(BaseModel):
    question: str = Field(..., min_length=1)
    max_steps: int = Field(4, ge=1, le=8)


class AgentResponse(BaseModel):
    trace: dict[str, Any]
    audit: list[dict[str, Any]]


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=__version__,
        backend=os.getenv("FINOPS_BACKEND", "mock"),
    )


@app.post("/v1/extract", response_model=ExtractResponse, tags=["extraction"])
def extract_signals(req: ExtractRequest) -> ExtractResponse:
    """Extract structured financial signals from a passage of text."""
    try:
        result = extract(req.text, req.source_id, _backend())
    except Exception as exc:  # pragma: no cover  — boundary
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ExtractResponse(
        output=result.output,
        backend=result.backend,
        model=result.model,
        json_valid_first_try=result.json_valid_first_try,
        retries=result.retries,
    )


@app.post("/v1/qa", tags=["qa"])
def qa(req: QARequest) -> dict[str, Any]:
    """Citation-grounded QA over the preset corpus.

    Phase 1: BM25 retrieval + concatenate top-k chunks as the answer (with their
    source_ids as citations). Phase 3+ swaps in the DPO-aligned generator.
    """
    retriever = _preset_retriever()
    hits = retriever.search(req.question, top_k=req.top_k)
    citations = [
        {
            "chunk_id": h.chunk.chunk_id,
            "source_id": h.chunk.source_id,
            "score": float(h.score),
            "preview": h.chunk.text[:240] + ("…" if len(h.chunk.text) > 240 else ""),
        }
        for h in hits
    ]
    answer = (
        " ".join(h.chunk.text for h in hits[:1])
        if hits
        else "No relevant evidence found in the indexed corpus."
    )
    return {
        "question": req.question,
        "answer": answer,
        "citations": citations,
        "top_k": req.top_k,
    }


@app.post("/v1/citations/verify", tags=["eval"])
def verify_citations(req: CitationFaithfulnessRequest) -> dict[str, Any]:
    """Phase 1 heuristic citation-faithfulness verifier."""
    report = verify_answer(req.answer, req.evidence, threshold=req.threshold)
    return {
        "metrics": report.as_dict(),
        "claims": [
            {
                "text": v.claim.text,
                "supported": v.supported,
                "coverage_ratio": round(v.coverage_ratio, 3),
                "missing_tokens": v.missing_tokens[:8],
            }
            for v in report.verified
        ],
    }


@app.post("/v1/agent", response_model=AgentResponse, tags=["agent"])
def run_agent(req: AgentRequest) -> AgentResponse:
    """Run the bounded agent loop on a question.

    Returns the full trace (steps + tool calls) + the audit log. The agent
    has access to tools: ``doc_search``, ``sql``, ``code_exec``, ``report``.
    """
    orch = _orchestrator()
    trace: AgentTrace = orch.run(req.question)
    audit_rows = [r.as_dict() for r in orch.audit.read_all()[-20:]]
    return AgentResponse(trace=trace.as_dict(), audit=audit_rows)


@app.get("/v1/agent/tools", tags=["agent"])
def list_tools() -> list[dict[str, Any]]:
    """List the tool manifests (name + description + JSON-schema)."""
    orch = _orchestrator()
    return [type(t).manifest() for t in orch._tools.values()]  # type: ignore[attr-defined]
