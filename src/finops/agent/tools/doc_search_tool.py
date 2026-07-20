"""Tool: doc_search.

Lets the agent search the indexed corpus for relevant chunks. Backed by any
retriever exposing ``.search(query, top_k)``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from finops.agent.tools.base import Tool, ToolResult


class DocSearchArgs(BaseModel):
    query: str = Field(..., description="Natural-language search query.")
    top_k: int = Field(5, ge=1, le=50, description="How many chunks to return.")


class DocSearchTool(Tool):
    name = "doc_search"
    description = "Search the indexed financial corpus for relevant passages."
    args_schema = DocSearchArgs

    def __init__(self, retriever):
        """`retriever` exposes `.search(query, top_k) -> list` with `.chunk` + `.score`."""
        self._retriever = retriever

    def run(self, args: BaseModel) -> ToolResult:
        a = DocSearchArgs.model_validate(args.model_dump() if isinstance(args, BaseModel) else args)
        try:
            hits = self._retriever.search(a.query, top_k=a.top_k)
        except Exception as e:
            return ToolResult(False, f"retrieval failed: {e}", {"query": a.query, "error": str(e)})

        rows: list[dict[str, Any]] = []
        for h in hits:
            chunk = h.chunk
            rows.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "source_id": getattr(chunk, "source_id", "unknown"),
                    "score": float(getattr(h, "score", 0.0)),
                    "text": chunk.text[:400] + ("…" if len(chunk.text) > 400 else ""),
                }
            )
        summary = f"{len(rows)} hits for '{a.query[:60]}'"
        return ToolResult(True, summary, {"query": a.query, "hits": rows})
