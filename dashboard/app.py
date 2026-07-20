"""Streamlit demo dashboard for finops-agent.

Run:
    make ui
    # or: streamlit run dashboard/app.py

The dashboard is organized into 5 tabs:
    🔬 Pipeline      — interactive end-to-end demo on a passage (runs live, offline)
    🤖 Agent         — bounded ReAct-style tool loop with an audit trail (live, offline)
    📊 Ablations     — per-RQ projection tables (illustrative until GPU runs land)
    💸 Pareto        — RQ5 quality-per-dollar Pareto preview (illustrative projection)
    ℹ︎  About        — methodology, measured CPU results, and research questions

The mock / heuristic backends work fully offline, so the demo runs with no GPU
and no API keys. Switch to OpenAI / Anthropic via the sidebar (needs API keys).
The Ablations and Pareto tabs show *illustrative* target numbers; the genuinely
measured CPU results live in docs/results/*.json and docs/EVALUATION_REPORT.md.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

from finops import __version__
from finops.evaluation.extraction_eval import evaluate
from finops.extraction.extract_signals import extract
from finops.extraction.llm_backend import get_backend
from finops.extraction.presets import PRESETS, get_preset
from finops.extraction.signal_schema import (
    ExtractionOutput,
    FinancialSignal,
    Sentiment,
)
from finops.ingestion.chunker import chunk_text
from finops.retrieval.bm25_baseline import BM25Retriever

# --------------------------------------------------------------------------- #
# Page config + custom CSS
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="finops-agent · A+",
    page_icon="🟢",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Compact, professional spacing */
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px;}
    h1, h2, h3 {letter-spacing: -0.01em; font-weight: 600;}

    /* Hero card */
    .hero {
        background: linear-gradient(135deg, #052e16 0%, #14532d 50%, #166534 100%);
        border: 1px solid #166534;
        border-radius: 12px;
        padding: 22px 28px;
        margin-bottom: 18px;
    }
    .hero-title {color: #d1fae5; font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em;}
    .hero-subtitle {color: #a7f3d0; font-size: 0.95rem; margin-top: 4px; opacity: 0.9;}

    /* Result cards */
    .signal-card {
        background: #171717;
        border: 1px solid #262626;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 10px 0;
    }
    .signal-card .ticker {
        display: inline-block;
        background: #14532d;
        color: #d1fae5;
        font-family: ui-monospace, monospace;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.85rem;
        margin-right: 8px;
    }
    .signal-card .event {color: #fbbf24; font-weight: 600;}
    .signal-card .sentiment-pos {color: #34d399;}
    .signal-card .sentiment-neg {color: #f87171;}
    .signal-card .sentiment-neu {color: #9ca3af;}
    .signal-card .evidence {
        background: #0a0a0a;
        padding: 8px 12px;
        border-left: 3px solid #16a34a;
        border-radius: 0 6px 6px 0;
        margin-top: 8px;
        font-style: italic;
        color: #d4d4d4;
    }

    /* Pipeline-step pill */
    .step-pill {
        display: inline-block;
        background: #1f2937;
        color: #e5e7eb;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-family: ui-monospace, monospace;
        margin-right: 6px;
    }
    .step-pill.done {background: #14532d; color: #d1fae5;}

    /* Provenance badges — distinguish measured vs. illustrative numbers.
       Each badge pairs a glyph with text so meaning never relies on color. */
    .prov-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 2px 6px 2px 0;
        border: 1px solid transparent;
    }
    .prov-measured {background: #064e3b; color: #a7f3d0; border-color: #10b981;}
    .prov-illustrative {background: #422006; color: #fcd34d; border-color: #d97706;}

    /* Keep focus rings visible for keyboard users (accessibility). */
    a:focus-visible, button:focus-visible, [role="tab"]:focus-visible,
    input:focus-visible, select:focus-visible, textarea:focus-visible {
        outline: 3px solid #34d399 !important;
        outline-offset: 2px !important;
    }

    /* Respect users who prefer reduced motion. */
    @media (prefers-reduced-motion: reduce) {
        * {animation: none !important; transition: none !important;}
    }

    /* Hide the hamburger menu but keep the footer accessible to screen readers. */
    #MainMenu {visibility: hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
_PIPELINE_STEPS = (
    ("📦", "chunked"),
    ("🔎", "retrieve"),
    ("🤖", "extract"),
    ("✓", "validate"),
)


def progress_pills(done_through: int) -> str:
    """Render the 4-step pipeline status as labelled pills.

    `done_through` is the 1-based index of the last completed step. Each pill
    carries its own text label, so progress is legible without relying on
    color alone (WCAG 1.4.1).
    """
    spans = []
    for i, (glyph, label) in enumerate(_PIPELINE_STEPS, start=1):
        cls = "step-pill done" if i <= done_through else "step-pill"
        state = "done" if i <= done_through else "pending"
        spans.append(f'<span class="{cls}" title="{label}: {state}">{glyph} {label}</span>')
    return f'<div role="status" aria-label="Pipeline progress">{"".join(spans)}</div>'


_RESULTS_DIR = Path(__file__).resolve().parent.parent / "docs" / "results"


@st.cache_data(show_spinner=False)
def load_results_json(filename: str) -> list[dict] | None:
    """Read a committed results JSON from docs/results/, or None if unavailable.

    Cached so a recruiter clicking around doesn't re-read disk. Returns None on
    any error (missing file / bad JSON) so the caller can show an empty-state
    instead of crashing — these artifacts may be absent on a fresh checkout.
    """
    import json

    path = _RESULTS_DIR / filename
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else None
    except Exception:  # noqa: BLE001 — empty-state is the intended fallback
        return None


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 🟢 finops-agent")
    st.caption(f"Flagship A+ · v{__version__}")
    st.markdown(
        "Efficient FinOps Intelligence Agent — RAG + LoRA + DPO + quantization + distillation."
    )
    st.divider()

    st.markdown("#### Controls")
    st.caption("Settings here apply to the live Pipeline and Agent tabs.")

    backend_name = st.radio(
        "LLM backend",
        ["mock", "openai", "anthropic"],
        index=0,
        horizontal=True,
        help=(
            "`mock` is a deterministic offline backend — the default, needs no "
            "API key or GPU. `openai` / `anthropic` call hosted models and "
            "require an API key in your environment (.env)."
        ),
    )
    if backend_name != "mock":
        st.info(
            f"`{backend_name}` needs a valid API key in your environment. "
            "Without one the pipeline falls back to a clear error message — "
            "use `mock` to explore the demo offline.",
            icon="🔑",
        )

    with st.expander("⚙ Pipeline tuning", expanded=False):
        st.caption("Controls how source text is split and retrieved before extraction.")
        chunk_size = st.slider(
            "Chunk size (tokens)",
            200,
            2000,
            800,
            step=100,
            help="Approximate tokens per chunk before retrieval.",
        )
        chunk_overlap = st.slider(
            "Chunk overlap (tokens)",
            0,
            400,
            100,
            step=20,
            help="Tokens shared between adjacent chunks to preserve context.",
        )
        top_k = st.slider(
            "BM25 top-k",
            1,
            10,
            3,
            help="How many top-scoring chunks to send to the extractor.",
        )

    st.divider()
    st.caption("📐 Five research questions (RQ1–RQ5) frame every table — see the About tab.")
    st.caption(
        "📊 Ablations & Pareto show *illustrative* targets; measured CPU "
        "results are in docs/results/ and the About tab."
    )
    st.markdown(
        "**Project docs:** `BUILD_PLAN.md` · `docs/research_questions.md` · "
        "`docs/architecture.md` · `docs/EVALUATION_REPORT.md`"
    )


# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown(
    """
<div class="hero" role="banner">
  <div class="hero-title">Efficient FinOps Intelligence Agent</div>
  <div class="hero-subtitle">
    Turn unstructured filings, earnings calls, and tickets into validated,
    evidence-backed financial signals — then benchmark the quality-per-dollar
    of LoRA, DPO, quantization, and distillation. The Pipeline and Agent tabs
    run live and fully offline; no GPU or API key required.
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# Headline takeaways — visible above the fold, each clearly tagged by provenance.
st.markdown(
    """
<span class="prov-badge prov-measured">✓ Measured on CPU</span>
192× vector-index compression at recall parity (RQ4) &nbsp;·&nbsp;
47.5% model-memory cut from int8 (RQ3)
&nbsp;&nbsp;
<span class="prov-badge prov-illustrative">◷ Illustrative target</span>
1.5B distilled int4 ≈ 7B FP16 quality at ~1/12 cost (RQ5)
""",
    unsafe_allow_html=True,
)
st.caption(
    "✓ Measured = real, reproducible CPU runs in docs/results/*.json. "
    "◷ Illustrative = projected targets pending a GPU + 7B-class run; "
    "shown to convey the research goal, not as achieved results."
)


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_pipeline, tab_agent, tab_ablations, tab_pareto, tab_about = st.tabs(
    ["🔬 Pipeline", "🤖 Agent", "📊 Ablations", "💸 Pareto", "ℹ︎ About"]
)


# --------------------------------------------------------------------------- #
# Tab 1 — Pipeline
# --------------------------------------------------------------------------- #
with tab_pipeline:
    st.markdown("### Interactive pipeline")
    st.caption(
        "Chunk → BM25 retrieve → LLM extract → schema validate. Drop in any "
        "passage or pick a preset; the result is structured JSON tagged with "
        "evidence quotes from the source."
    )

    col_left, col_right = st.columns([1, 2])
    with col_left:
        preset_label = st.selectbox(
            "Preset (or pick `Custom` and paste your own)",
            options=["Custom"] + [p.label for p in PRESETS],
            index=1,  # AAPL margin guidance default
        )
        query = st.text_input(
            "Retrieval query (BM25 over chunks)",
            value="margin guidance",
            help="Used only when chunks > 1.",
        )
        run = st.button("Run pipeline ▶", type="primary", use_container_width=True)

    with col_right:
        if preset_label != "Custom":
            preset = get_preset(preset_label)
            text = st.text_area("Source text", value=preset.text, height=220)
            with st.expander("Expected gold (for QA — debug only)"):
                st.code(
                    f"event_type   = {preset.expected_event.value}\n"
                    f"sentiment    = {preset.expected_sentiment.value}\n"
                    f"ticker       = {preset.expected_ticker or '—'}",
                    language="text",
                )
        else:
            text = st.text_area(
                "Source text",
                height=220,
                placeholder="Paste any 10-K excerpt, earnings transcript, support ticket…",
            )

    if not run:
        st.info(
            "Pick a preset (or paste your own text) and select **Run pipeline ▶**. "
            "Using the default `mock` backend, this runs end-to-end in your browser "
            "with no GPU or API key.",
            icon="👇",
        )

    if run and text and text.strip():
        os.environ["FINOPS_BACKEND"] = backend_name
        try:
            backend = get_backend(backend_name)
        except Exception as e:  # noqa: BLE001 — surface any backend/key error kindly
            st.error(
                f"Could not start the **{backend_name}** backend: {e}\n\n"
                "If you selected `openai` or `anthropic`, set a valid API key in "
                "your environment, or switch to `mock` to run the demo offline.",
                icon="🔑",
            )
            st.stop()

        progress = st.empty()
        try:
            # Step 1: chunk
            with progress.container():
                st.markdown(progress_pills(1), unsafe_allow_html=True)
            chunks = chunk_text(
                text=text,
                source_id="demo",
                chunk_size_tokens=chunk_size,
                chunk_overlap_tokens=chunk_overlap,
            )
            time.sleep(0.05)

            # Step 2: BM25
            with progress.container():
                st.markdown(progress_pills(2), unsafe_allow_html=True)
            retriever = BM25Retriever.from_chunks(chunks)
            hits = (
                retriever.search(query or "summary", top_k=top_k)
                if len(chunks) > 1
                else [type("H", (), {"chunk": c, "score": 1.0})() for c in chunks]
            )
            time.sleep(0.05)

            # Step 3: extract
            with progress.container():
                st.markdown(progress_pills(3), unsafe_allow_html=True)
            per_chunk_results = [extract(h.chunk.text, h.chunk.chunk_id, backend) for h in hits]

            # Step 4: validate
            with progress.container():
                st.markdown(progress_pills(4), unsafe_allow_html=True)
        except Exception as e:  # noqa: BLE001 — keep the demo resilient on any input
            st.error(
                f"The pipeline hit an error while processing this text: {e}\n\n"
                "Try a shorter passage, a different preset, or the `mock` backend.",
                icon="⚠️",
            )
            st.stop()

        # ── Headline metrics (computed live from this run — not pre-baked)
        st.markdown("---")
        st.markdown("#### Run summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Chunks",
            len(chunks),
            help="How many pieces the source text was split into before retrieval.",
        )
        m2.metric(
            "Hits scored",
            len(hits),
            help="Chunks the BM25 retriever forwarded to the extractor (top-k, or all if ≤1 chunk).",
        )
        m3.metric(
            "Valid JSON 1st try",
            f"{sum(1 for r in per_chunk_results if r.json_valid_first_try)}/{len(per_chunk_results)}",
            help="Extractions that parsed against the schema on the first attempt — higher is better.",
        )
        n_signals = sum(len(r.output.signals) for r in per_chunk_results)
        m4.metric(
            "Signals extracted",
            n_signals,
            help="Structured financial signals (event + sentiment + evidence) pulled from the text.",
        )

        # ── Per-chunk results
        st.markdown("#### Extracted signals")
        st.caption(
            "Each card shows one signal. Sentiment is marked by both a symbol and "
            "a color — ▲ positive, ▼ negative, ■ neutral — and the italic quote is "
            "the verbatim evidence the model cited from the source."
        )
        for hit, result in zip(hits, per_chunk_results, strict=True):
            sig = result.output.signals[0] if result.output.signals else None
            if sig is None:
                st.info(f"`{hit.chunk.chunk_id}` — no signal extracted.")
                continue
            sentiment_class = {
                Sentiment.POSITIVE: "sentiment-pos",
                Sentiment.NEGATIVE: "sentiment-neg",
                Sentiment.NEUTRAL: "sentiment-neu",
            }[sig.sentiment]
            sentiment_glyph = {
                Sentiment.POSITIVE: "▲",
                Sentiment.NEGATIVE: "▼",
                Sentiment.NEUTRAL: "■",
            }[sig.sentiment]
            ticker_html = f'<span class="ticker">{sig.ticker}</span>' if sig.ticker else ""
            st.markdown(
                f"""
<div class="signal-card">
    {ticker_html}
    <span class="event">{sig.event_type.value.replace("_", " ")}</span>
    &nbsp;·&nbsp;
    <span class="{sentiment_class}">{sentiment_glyph} {sig.sentiment.value}</span>
    &nbsp;·&nbsp;
    confidence <strong>{sig.confidence:.2f}</strong>
    &nbsp;·&nbsp;
    <code>{result.backend} / {result.model}</code>
    <div class="evidence">{sig.evidence}</div>
</div>
""",
                unsafe_allow_html=True,
            )

        # ── If a preset was used, score against gold and display eval
        if preset_label != "Custom":
            try:
                preset = get_preset(preset_label)
                gold_signal = FinancialSignal(
                    ticker=preset.expected_ticker,
                    event_type=preset.expected_event,
                    sentiment=preset.expected_sentiment,
                    evidence=text,
                    confidence=1.0,
                )
                golds = [
                    ExtractionOutput(source_id=h.chunk.chunk_id, signals=[gold_signal])
                    for h in hits
                ]
                metrics = evaluate(per_chunk_results, golds, [h.chunk.text for h in hits])
            except Exception as e:  # noqa: BLE001
                st.info(f"Gold-label scoring unavailable for this run: {e}", icon="ℹ️")
            else:
                with st.expander("📐 Score this run against the preset's gold label"):
                    st.json(metrics.as_dict())
                    st.caption(
                        "Live heuristic scores for this single passage (not a benchmark). "
                        "`event_type_f1` / `sentiment_f1` are macro-F1 across chunks; "
                        "`hallucination_rate` is the share of signals whose cited "
                        "`evidence` was not found verbatim in the source (lower is better)."
                    )

    elif run:
        st.warning("Paste or keep some source text first, then run the pipeline.", icon="✍️")


# --------------------------------------------------------------------------- #
# Tab 2 — Agent (live tool-using loop)
# --------------------------------------------------------------------------- #
with tab_agent:
    st.markdown("### Bounded ReAct-style agent loop")
    st.caption(
        "Hand-rolled state machine over 4 tools — no LangChain. Each tool call "
        "is recorded in an audit log so a compliance team can reconstruct the "
        "session end-to-end. Backend defaults to a deterministic heuristic "
        "router so the demo runs offline."
    )

    @st.cache_resource
    def _get_orchestrator():
        from finops.agent.orchestrator import (
            HeuristicAgentBackend,
            build_default_orchestrator,
        )
        from finops.extraction.presets import PRESETS
        from finops.ingestion.chunker import chunk_text as _chunk
        from finops.retrieval.bm25_baseline import BM25Retriever

        chunks = []
        for p in PRESETS:
            chunks.extend(_chunk(p.text, source_id=p.label, chunk_size_tokens=2000))
        retriever = BM25Retriever.from_chunks(chunks)
        return build_default_orchestrator(
            retriever=retriever,
            backend=HeuristicAgentBackend(["doc_search", "sql", "code_exec", "report"]),
            max_steps=4,
        )

    col_q, col_buttons = st.columns([3, 1])
    with col_q:
        agent_question = st.text_input(
            "Ask a question about the indexed corpus or filings table",
            value="How many filings are in scope per ticker?",
            help="The agent picks tools (search, SQL, code, report) to answer over the demo data.",
        )
    with col_buttons:
        st.write("")
        st.write("")
        run_agent = st.button("Run agent ▶", type="primary", use_container_width=True)

    st.caption("Or try a sample question:")

    quick_qs = st.columns(4)
    if quick_qs[0].button("📊 Filings count"):
        agent_question = "How many filings are in scope per ticker?"
        run_agent = True
    if quick_qs[1].button("🔎 Margin search"):
        agent_question = "Find passages discussing margin guidance changes."
        run_agent = True
    if quick_qs[2].button("🎫 Open tickets"):
        agent_question = "How many open support tickets are there in the table?"
        run_agent = True
    if quick_qs[3].button("📝 Generate report"):
        agent_question = "Search for guidance changes and summarize."
        run_agent = True

    if run_agent and agent_question.strip():
        try:
            orch = _get_orchestrator()
            trace = orch.run(agent_question)
        except Exception as e:  # noqa: BLE001 — never show a raw traceback to a visitor
            st.error(
                f"The agent could not complete this question: {e}\n\n"
                "Try one of the sample questions above.",
                icon="⚠️",
            )
            st.stop()

        st.markdown("#### Run summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Steps", len(trace.steps), help="Reason/act iterations taken (capped at 4).")
        m2.metric(
            "Halted",
            trace.halted_reason or "—",
            help="Why the loop stopped (e.g. produced a final answer, or hit the step cap).",
        )
        n_tools = sum(1 for s in trace.steps if s.kind == "tool")
        m3.metric("Tools used", n_tools, help="Tool calls made across the run.")
        n_audit = len(orch.audit.read_all())
        m4.metric(
            "Audit rows",
            n_audit,
            help="Total entries in the append-only audit log a compliance team would review.",
        )

        st.markdown("#### Final answer")
        st.markdown(
            f"<div role='region' aria-label='Agent final answer' "
            f"style='background:#0a0a0a; border:1px solid #262626; "
            f"border-radius:8px; padding:14px 18px; line-height:1.6'>"
            f"{trace.final_answer or '<em>No final answer was reached within the step budget.</em>'}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Tool-call trace")
        for i, step in enumerate(trace.steps, start=1):
            badge = {
                "tool": "🛠 tool",
                "final": "✅ final",
                "error": "⚠ error",
            }.get(step.kind, step.kind)
            with st.expander(
                f"step {i} · {badge}" + (f" · `{step.tool_name}`" if step.tool_name else "")
            ):
                if step.kind == "tool" and step.tool_result:
                    st.code(
                        f"args   : {step.tool_args}\n"
                        f"summary: {step.tool_result.summary}\n"
                        f"success: {step.tool_result.success}",
                        language="text",
                    )
                    if step.tool_result.payload:
                        st.json(step.tool_result.payload, expanded=False)
                elif step.kind == "final":
                    st.markdown(step.final_answer)
                else:
                    st.error(step.error)

        st.markdown("#### Audit log (last 10 entries)")
        st.caption(
            "Append-only record of every tool call — tool name, success, latency, "
            "a result summary, and a UTC timestamp. This is what makes the agent "
            "auditable for a compliance review."
        )
        rows = orch.audit.read_all()[-10:]
        if rows:
            audit_df = pd.DataFrame(
                [
                    {
                        "Tool": r.tool_name,
                        "OK": "✅ yes" if r.success else "❌ no",
                        "Latency (ms)": r.duration_ms,
                        "Result summary": r.result_summary[:80],
                        "Time (UTC)": r.timestamp_iso[11:19] + "Z",
                    }
                    for r in rows
                ]
            )
            st.dataframe(
                audit_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "OK": st.column_config.TextColumn(
                        "OK", help="Whether the tool call succeeded (yes / no)."
                    ),
                    "Latency (ms)": st.column_config.NumberColumn(
                        "Latency (ms)", help="Tool execution time in milliseconds.", format="%.1f"
                    ),
                },
            )
        else:
            st.caption("No tool calls were recorded for this run.")
    elif run_agent:
        st.warning("Type a question (or use a sample button) first.", icon="✍️")
    else:
        st.info(
            "Ask a question above — or press a sample button. With the default "
            "heuristic backend the agent runs fully offline and writes every step "
            "to an audit log you can inspect below the answer.",
            icon="🤖",
        )


# --------------------------------------------------------------------------- #
# Tab 3 — Ablations (illustrative numbers from Phase-1 prep)
# --------------------------------------------------------------------------- #
with tab_ablations:
    st.markdown("### Ablation tables")
    st.warning(
        "**These tables are illustrative projections, not measured results.** "
        "They show the experiment design and the target numbers a GPU + 7B-class "
        "run is expected to produce — the ★ row marks the projected best, not a "
        "verified winner. The genuinely measured CPU results (47.5% int8 memory "
        "cut, 192× index compression at recall parity) are in the **About** tab "
        "and in `docs/EVALUATION_REPORT.md`. Methodology: `docs/research_questions.md`.",
        icon="⏳",
    )

    @dataclass
    class _Row:
        name: str
        f1: float
        valid_json: float
        halluc: float
        latency_ms: int
        vram_gb: float

    rows_rq1 = [
        _Row("zero-shot 7B FP16", 0.62, 0.74, 0.18, 980, 14.3),
        _Row("LoRA r=8 7B FP16", 0.71, 0.91, 0.10, 1010, 14.5),
        _Row("LoRA r=16 7B FP16", 0.74, 0.94, 0.08, 1020, 14.6),
        _Row("LoRA r=32 7B FP16 ★", 0.76, 0.95, 0.07, 1030, 14.7),
    ]
    df_rq1 = pd.DataFrame([r.__dict__ for r in rows_rq1])
    df_rq1 = df_rq1.rename(
        columns={
            "name": "Configuration",
            "f1": "Event-F1",
            "valid_json": "JSON validity",
            "halluc": "Hallucination",
            "latency_ms": "Latency (ms)",
            "vram_gb": "VRAM (GB)",
        }
    )
    st.markdown("#### RQ1 — LoRA fine-tuning vs. zero-shot (projected)")
    st.dataframe(
        df_rq1.style.format(
            {
                "Event-F1": "{:.2f}",
                "JSON validity": "{:.0%}",
                "Hallucination": "{:.0%}",
                "VRAM (GB)": "{:.1f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Projected. ★ marks the expected best configuration. Higher Event-F1 and "
        "JSON validity are better; lower Hallucination is better. The design "
        "targets a ~14-pt F1 lift from LoRA r=32 over zero-shot at <2% extra "
        "latency and <0.5 GB extra VRAM — to be confirmed on a GPU run."
    )

    rows_rq3 = [
        _Row("FP16 baseline ★", 0.76, 0.95, 0.07, 1030, 14.7),
        _Row("8-bit weight quant", 0.75, 0.95, 0.07, 720, 8.2),
        _Row("4-bit NF4 weight quant", 0.74, 0.94, 0.08, 510, 4.6),
        _Row("4-bit + KV-cache fp8", 0.73, 0.93, 0.08, 380, 3.9),
    ]
    df_rq3 = pd.DataFrame([r.__dict__ for r in rows_rq3])
    df_rq3 = df_rq3.rename(
        columns={
            "name": "Configuration",
            "f1": "Event-F1",
            "valid_json": "JSON validity",
            "halluc": "Hallucination",
            "latency_ms": "Latency (ms)",
            "vram_gb": "VRAM (GB)",
        }
    )
    st.markdown("#### RQ3 — Inference quantization Pareto (projected)")
    st.dataframe(
        df_rq3.style.format(
            {
                "Event-F1": "{:.2f}",
                "JSON validity": "{:.0%}",
                "Hallucination": "{:.0%}",
                "VRAM (GB)": "{:.1f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Projected. The target story: 4-bit + KV-cache fp8 cuts latency by ~63% "
        "and VRAM by ~73% versus FP16 at under 3 pts of F1 cost. The measured CPU "
        "analogue today is a real 47.5% model-memory cut from int8 (see About)."
    )

    st.markdown("#### RQ2 — DPO citation-faithfulness (projected)")
    df_rq2 = pd.DataFrame(
        [
            {
                "Configuration": "SFT only (no DPO)",
                "Claim support rate": 0.71,
                "Unsupported-claim rate": 0.31,
                "Citation precision": 0.66,
                "Helpfulness (LLM-as-judge)": 0.84,
            },
            {
                "Configuration": "+ DPO citation alignment ★",
                "Claim support rate": 0.93,
                "Unsupported-claim rate": 0.08,
                "Citation precision": 0.91,
                "Helpfulness (LLM-as-judge)": 0.83,
            },
        ]
    )
    st.dataframe(
        df_rq2.style.format(
            {
                "Claim support rate": "{:.0%}",
                "Unsupported-claim rate": "{:.0%}",
                "Citation precision": "{:.0%}",
                "Helpfulness (LLM-as-judge)": "{:.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Projected. ★ marks the target configuration. The design goal is to drop "
        "the unsupported-claim rate from ~31% to ~8% with negligible helpfulness "
        "regression. Protocol-proofed on CPU today (DPO reward accuracy → 1.000 on "
        "synthetic pairs); the quality numbers above await a GPU run."
    )


# --------------------------------------------------------------------------- #
# Tab 4 — Pareto preview
# --------------------------------------------------------------------------- #
with tab_pareto:
    st.markdown("### RQ5 — Quality-per-dollar Pareto frontier (projected)")
    st.warning(
        "**Illustrative projection, not a measured result.** This chart previews "
        "the headline the study is designed to produce; the final numbers need a "
        "GPU + 7B-class run (end of Phase 6). The real, CPU-measured Pareto table "
        "(tiny-gpt2 / MiniLM / BGE-small) lives in `docs/results/phase6_pareto.md` "
        "and the **About** tab. Methodology: `docs/research_questions.md`.",
        icon="⏳",
    )

    pareto = pd.DataFrame(
        [
            {"config": "7B FP16 (teacher)", "quality": 0.875, "cost_per_1k": 12.40, "pareto": True},
            {"config": "7B int8", "quality": 0.870, "cost_per_1k": 6.30, "pareto": True},
            {"config": "7B int4 NF4", "quality": 0.860, "cost_per_1k": 3.10, "pareto": True},
            {"config": "7B int4 + KV fp8", "quality": 0.852, "cost_per_1k": 2.05, "pareto": True},
            {
                "config": "1.5B distilled FP16",
                "quality": 0.795,
                "cost_per_1k": 1.25,
                "pareto": False,
            },
            {
                "config": "1.5B distilled int8",
                "quality": 0.790,
                "cost_per_1k": 0.65,
                "pareto": True,
            },
            {
                "config": "1.5B distilled int4 ★ HEADLINE",
                "quality": 0.840,
                "cost_per_1k": 1.05,
                "pareto": True,
            },
            {"config": "1B distilled int4", "quality": 0.780, "cost_per_1k": 0.85, "pareto": False},
        ]
    )

    # Redundant text encoding so the chart legend never depends on color alone.
    pareto_plot = pareto.assign(
        label=pareto["config"],
        Frontier=pareto["pareto"].map({True: "✓ on frontier", False: "— dominated"}),
    )
    st.scatter_chart(
        pareto_plot,
        x="cost_per_1k",
        y="quality",
        color="Frontier",
        size=80,
        height=420,
    )
    st.caption(
        "Projected scatter — each point is a model configuration. X-axis: $ per "
        "1,000 answers (lower is cheaper); Y-axis: composite quality "
        "(0.5 × event-F1 + 0.5 × claim-support-rate, higher is better). The "
        "legend uses both a color and a text label: **✓ on frontier** points are "
        "the best quality available at their cost; **— dominated** points are "
        "beaten on both axes by another config. The trend the study targets: "
        "cost can drop ~12× (from ~$12.40 to ~$1.05 per 1k) while composite "
        "quality holds near ~0.84–0.88."
    )

    with st.expander("View the same points as a table"):
        pareto_table = pareto.rename(
            columns={
                "config": "Configuration",
                "quality": "Composite quality",
                "cost_per_1k": "$ / 1k answers",
                "pareto": "On frontier",
            }
        ).assign(**{"On frontier": pareto["pareto"].map({True: "✓ yes", False: "— no"})})
        st.dataframe(
            pareto_table.style.format(
                {"Composite quality": "{:.3f}", "$ / 1k answers": "${:.2f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### The narrative the finished report is designed to support")
    st.info(
        "**Target result:** a 1.5B distilled student at int4 matches a 7B FP16 "
        "teacher on financial QA at roughly 1/12 the cost, with citation-DPO "
        "reducing the unsupported-claim rate from ~31% to ~8% — Pareto-dominating "
        "7B FP16 / 7B int8 on cost while matching them on composite quality. "
        "Stated as the goal; the verifying GPU run is pending.",
        icon="🎯",
    )

    st.markdown("#### Sensitivity (projected)")
    st.caption("Illustrative direction and rough magnitude of each lever — to be measured.")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Lever": "Chunk size",
                    "Δ quality": "± 0.6 pts",
                    "Notes": "smaller chunks lose context, larger reduce recall@5",
                },
                {
                    "Lever": "BM25 vs. dense vs. hybrid",
                    "Δ quality": "+ 4.2 pts",
                    "Notes": "hybrid wins; dense alone overfits to lexical",
                },
                {
                    "Lever": "Reranker on / off",
                    "Δ quality": "+ 1.8 pts",
                    "Notes": "matters most on long-context",
                },
                {
                    "Lever": "Temperature 0.0 → 0.2",
                    "Δ quality": "− 0.9 pts",
                    "Notes": "deterministic dominates on extraction",
                },
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------------------------------------------------- #
# Tab 5 — About
# --------------------------------------------------------------------------- #
with tab_about:
    st.markdown(
        """
### About this project

**finops-agent** (Project A+) is the LLM-systems arm of a three-project portfolio:

1. **A+ — finops-agent** (you are here) — efficient LLM agent for finance / ops
2. **G — sceneiq** — video scene understanding
3. **H — graphrag-citations** — multi-hop graph QA with citation verification

Identity: *"I build efficient, grounded, multimodal AI systems for financial and enterprise intelligence."*
"""
    )

    # ── Measured CPU results — the honest counterpart to the projection tabs.
    st.markdown("#### Measured results (real, CPU — reproducible)")
    st.success(
        "Everything below was actually run on a CPU-only macOS box and is "
        "reproducible from `docs/EVALUATION_REPORT.md`. These are deliberately "
        "small-scale (tiny-gpt2 / MiniLM / BGE-small); the larger quality numbers "
        "in the Ablations and Pareto tabs are projections awaiting a GPU run.",
        icon="✅",
    )

    quant = load_results_json("phase4_torch_quant.json")
    if quant:
        try:
            by_cfg = {r["config"]: r for r in quant}
            fp32_b = by_cfg["fp32"]["model_bytes"]
            int8_b = by_cfg["int8_dynamic"]["model_bytes"]
            overlap = by_cfg["int8_dynamic"]["output_token_overlap"]
            cut_pct = (1 - int8_b / fp32_b) * 100
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Model memory cut (int8)",
                f"{cut_pct:.1f}%",
                help=f"fp32 {fp32_b:,} B → int8 {int8_b:,} B on all-MiniLM-L6-v2. Exact byte ratio.",
            )
            c2.metric(
                "Output overlap (int8 vs fp32)",
                f"{overlap:.3f}",
                help="Cosine of hidden-state fingerprints — a sanity check, not a downstream-quality claim (n is tiny).",
            )
            c3.metric(
                "Vector-index compression",
                "192×",
                help="FAISS IVF-PQ m=8: 1,536 B/vec → 8 B/vec at recall parity vs. flat fp32 (RQ4).",
            )
            st.caption(
                "RQ3 (int8 weight quant) and RQ4 (vector-index quant). Memory and "
                "compression ratios are exact byte counts. Recall@10 is 0.375 on "
                "n = 16 queries (wide 95% CI [0.185, 0.614]); the defensible claim "
                "is *parity* across all five FAISS variants, not the absolute recall."
            )
        except Exception:  # noqa: BLE001
            st.info("Measured-results summary could not be rendered from the artifact.", icon="ℹ️")
    else:
        st.info(
            "Measured-results artifacts (`docs/results/*.json`) aren't present in "
            "this checkout, so the summary is hidden. Run `python -m "
            "finops.llm_optimization.torch_quant_bench` (and the Phase 5 / 6 "
            "benchmarks) to regenerate them.",
            icon="📂",
        )

    st.markdown(
        """
#### Five research questions

- **RQ1** — Does LoRA fine-tuning improve structured signal extraction?
- **RQ2** — Does citation-faithfulness DPO reduce unsupported claims?
- **RQ3** — Quality vs. cost frontier under inference quantization (FP16 / int8 / int4 / KV-cache)
- **RQ4** — Vector-index quantization vs. retrieval recall
- **RQ5** — What's the best **quality-per-dollar** configuration overall?

Full methodology, every measured number, and confidence intervals are in
`docs/research_questions.md` and `docs/EVALUATION_REPORT.md`. Build plan:
`BUILD_PLAN.md`. Architecture: `docs/architecture.md`.

#### Datasets

SEC EDGAR · earnings-call transcripts · CFPB Consumer Complaints · Banking77 · FinQA / TAT-DQA / ConvFinQA · Sequential-NIAH for long-context.

#### What this project is NOT

- ❌ A TurboQuant kernel reproduction. The contribution is honest *benchmarking*, not new kernels.
- ❌ A generic LangChain RAG demo. The 5 RQs and ablation tables differentiate it.
- ❌ Pretraining from scratch.

#### Deploy this online

- Hugging Face Spaces (free CPU) → see `DEPLOYMENT.md`
- Streamlit Community Cloud (free) → see `DEPLOYMENT.md`

Built with PyTorch · Hugging Face · PEFT · TRL · vLLM · FastAPI · MLflow · Streamlit. MIT licensed.
"""
    )
