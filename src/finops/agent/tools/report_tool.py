"""Tool: report.

Generates a small HTML report from structured findings the agent assembles.
Used as the final step of an agent run for the IBM "stakeholder-ready
HTML reporting" framing.

Phase 1 produces a self-contained HTML string (no template engine) that's
trivial to email or save to disk. Phase 4 will add a real template + branding
+ optional PDF export.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from finops.agent.tools.base import Tool, ToolResult


class ReportSection(BaseModel):
    heading: str
    body_md: str


class ReportArgs(BaseModel):
    title: str = Field(..., max_length=200)
    summary: str = Field("", max_length=2000)
    sections: list[ReportSection] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)


class ReportTool(Tool):
    name = "report"
    description = "Render a stakeholder-ready HTML report from structured findings."
    args_schema = ReportArgs

    def run(self, args: BaseModel) -> ToolResult:
        a = ReportArgs.model_validate(args.model_dump() if isinstance(args, BaseModel) else args)

        sections_html = "\n".join(
            f"<section><h2>{html.escape(s.heading)}</h2>"
            f"<div>{_md_to_html(s.body_md)}</div></section>"
            for s in a.sections
        )
        findings_html = ""
        if a.findings:
            findings_html = (
                "<section><h2>Key findings</h2><ul>"
                + "".join(f"<li>{html.escape(f)}</li>" for f in a.findings)
                + "</ul></section>"
            )

        rendered = REPORT_TEMPLATE.format(
            title=html.escape(a.title),
            generated=datetime.now(UTC).isoformat(timespec="seconds"),
            summary=html.escape(a.summary),
            sections=sections_html,
            findings=findings_html,
        )

        payload: dict[str, Any] = {
            "title": a.title,
            "html": rendered,
            "n_sections": len(a.sections),
            "n_findings": len(a.findings),
        }
        return ToolResult(True, f"report rendered ({len(rendered)} chars)", payload)


def _md_to_html(md: str) -> str:
    """Tiny markdown-ish converter — paragraphs and basic emphasis only."""
    safe = html.escape(md.strip())
    paragraphs = [p for p in safe.split("\n\n") if p.strip()]
    return "".join(f"<p>{p.replace(chr(10), '<br/>')}</p>" for p in paragraphs)


REPORT_TEMPLATE = """\
<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"/>
<title>{title}</title>
<style>
    body {{ font-family: ui-sans-serif, system-ui; max-width: 720px; margin: 30px auto;
            color: #1f2937; line-height: 1.6; padding: 0 16px; }}
    h1 {{ color: #111827; letter-spacing: -0.01em; }}
    h2 {{ color: #14532d; margin-top: 1.6em; }}
    .meta {{ color: #6b7280; font-size: 0.9em; }}
    section {{ margin-top: 1.2em; }}
    ul {{ padding-left: 1.2em; }}
    li {{ margin: 0.3em 0; }}
</style></head><body>
<h1>{title}</h1>
<p class="meta">Generated {generated} UTC by finops-agent.</p>
<section><p>{summary}</p></section>
{sections}
{findings}
</body></html>
"""
