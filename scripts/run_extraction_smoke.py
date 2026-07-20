"""End-to-end smoke test exercising the full Phase-1 pipeline.

What it covers:
    1. Ingest (synthetic SEC-style passages)
    2. Chunk with token-bounded semantic chunker
    3. BM25 retrieval — and recall@k / MRR / Hit@k against gold mappings
    4. Mock LLM extraction with retry-on-invalid-JSON
    5. Extraction eval — JSON validity / event-F1 / sentiment-F1 / hallucination
    6. Citation-faithfulness eval (Phase-1 heuristic)
    7. Agent run — heuristic backend hits the doc_search + sql tools
    8. Audit log inspection

Runs offline using the MockLLMBackend + heuristic agent so it works in CI
without API keys or model downloads. Exits non-zero on regression.

Usage:
    make smoke
"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from finops.agent.orchestrator import build_default_orchestrator  # noqa: E402
from finops.evaluation.citation_faithfulness import verify_answer  # noqa: E402
from finops.evaluation.extraction_eval import evaluate, summary_table  # noqa: E402
from finops.evaluation.retrieval_eval import (  # noqa: E402
    RetrievalExample,
    evaluate_retriever,
)
from finops.evaluation.retrieval_eval import (  # noqa: E402
    summary_table as retr_table,
)
from finops.extraction.extract_signals import extract  # noqa: E402
from finops.extraction.llm_backend import MockLLMBackend  # noqa: E402
from finops.extraction.signal_schema import (  # noqa: E402
    EventType,
    ExtractionOutput,
    FinancialSignal,
    Sentiment,
)
from finops.ingestion.chunker import chunk_text  # noqa: E402
from finops.retrieval.bm25_baseline import BM25Retriever  # noqa: E402

# --------------------------------------------------------------------------- #
# Synthetic mini-corpus with gold labels
# --------------------------------------------------------------------------- #

GOLD_LABELED_PASSAGES = [
    (
        "AAPL_excerpt_1",
        "Apple Inc. lowered its gross margin guidance for the upcoming quarter "
        "due to higher input costs and an unfavorable foreign-exchange impact. "
        "Management noted margin pressure is likely to persist through year-end.",
        "AAPL",
        EventType.MARGIN_PRESSURE,
        Sentiment.NEGATIVE,
    ),
    (
        "MSFT_excerpt_1",
        "Microsoft Corp. raised its revenue guidance for fiscal Q3, citing "
        "strong cloud-services growth and expanding enterprise adoption.",
        "MSFT",
        EventType.GUIDANCE_CHANGE,
        Sentiment.POSITIVE,
    ),
    (
        "NVDA_excerpt_1",
        "Nvidia disclosed a supply-chain risk affecting GPU shipments in the "
        "second half, attributed to packaging-capacity constraints at a key supplier.",
        "NVDA",
        EventType.SUPPLY_CHAIN,
        Sentiment.NEGATIVE,
    ),
]


def _build_gold(source_id, ticker, event, sentiment, evidence):
    return ExtractionOutput(
        source_id=source_id,
        signals=[
            FinancialSignal(
                ticker=ticker,
                event_type=event,
                sentiment=sentiment,
                evidence=evidence,
                confidence=0.9,
            )
        ],
    )


def main() -> int:
    backend = MockLLMBackend()
    logger.info("=" * 60)
    logger.info("Phase 1 smoke — full pipeline (mock backend, heuristic agent)")
    logger.info("=" * 60)

    # ----- 1) chunk -----
    all_chunks = []
    for source_id, text, *_ in GOLD_LABELED_PASSAGES:
        all_chunks.extend(chunk_text(text, source_id=source_id))
    logger.info(f"[1] chunked {len(GOLD_LABELED_PASSAGES)} passages → {len(all_chunks)} chunks")

    # ----- 2) BM25 retrieval -----
    retriever = BM25Retriever.from_chunks(all_chunks)
    top_hits = retriever.search("margin guidance lowered", top_k=3)
    logger.info(
        f"[2] BM25 top-3 for 'margin guidance lowered': {[h.chunk.source_id for h in top_hits]}"
    )

    # ----- 3) retrieval eval -----
    ids_by_source = {c.source_id: c.chunk_id for c in all_chunks}
    retr_examples = [
        RetrievalExample(
            query="margin guidance",
            relevant_chunk_ids=frozenset({ids_by_source["AAPL_excerpt_1"]}),
        ),
        RetrievalExample(
            query="cloud-services growth guidance",
            relevant_chunk_ids=frozenset({ids_by_source["MSFT_excerpt_1"]}),
        ),
        RetrievalExample(
            query="supply chain GPU shipments",
            relevant_chunk_ids=frozenset({ids_by_source["NVDA_excerpt_1"]}),
        ),
    ]
    retr_metrics = evaluate_retriever(retriever, retr_examples, top_k=3)
    logger.info("[3] retrieval eval:\n" + retr_table(retr_metrics))

    # ----- 4) extraction -----
    results, gold_outs, sources = [], [], []
    for source_id, text, ticker, event, sentiment in GOLD_LABELED_PASSAGES:
        results.append(extract(text, source_id, backend))
        gold_outs.append(_build_gold(source_id, ticker, event, sentiment, evidence=text))
        sources.append(text)

    # ----- 5) extraction eval -----
    metrics = evaluate(results, gold_outs, sources)
    logger.info("[5] extraction eval:\n" + summary_table(metrics))

    # ----- 6) citation faithfulness on a synthesized answer -----
    answer = (
        "Apple lowered margin guidance for Q4 due to higher input costs. "
        "Microsoft acquired a cybersecurity vendor — but no acquisition appears here."
    )
    evidence = " ".join(sources[:1])  # only AAPL passage in evidence
    cf_report = verify_answer(answer, evidence)
    logger.info(f"[6] citation faithfulness: {cf_report.as_dict()}")
    assert cf_report.n_claims >= 2, "claim splitter regression"

    # ----- 7) agent end-to-end -----
    orch = build_default_orchestrator(retriever=retriever)
    trace = orch.run("How many filings are in scope?")
    logger.info(f"[7] agent halted_reason={trace.halted_reason} steps={len(trace.steps)}")
    if trace.final_answer:
        logger.info(f"    final_answer: {trace.final_answer[:200]}")

    # ----- 8) audit log -----
    audit_rows = orch.audit.read_all()
    logger.info(f"[8] audit log: {len(audit_rows)} row(s)")
    for r in audit_rows:
        logger.info(f"    [{r.timestamp_iso}] {r.tool_name} success={r.success} {r.duration_ms}ms")

    # ----- acceptance -----
    if metrics.json_validity_rate <= 0:
        logger.error("Smoke FAILED: zero valid JSON outputs.")
        return 1
    if retr_metrics.recall_at_k <= 0:
        logger.error("Smoke FAILED: retrieval recall is zero.")
        return 1
    if not trace.steps:
        logger.error("Smoke FAILED: agent took no steps.")
        return 1
    logger.info("✅ Smoke OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
