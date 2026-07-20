"""Extraction-quality evaluation (RQ1 metrics).

Three primary metrics:
    1. JSON validity rate    — fraction parseable into the schema on first try
    2. Field-level F1        — per-field correctness against ground truth
    3. Hallucination rate    — fraction of `evidence` strings NOT verbatim in source

The RQ2 metric — citation-faithfulness — is a stricter NLI-based check and lives
in evaluation/citation_faithfulness.py (Phase 3).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from finops.extraction.extract_signals import ExtractionResult
from finops.extraction.signal_schema import ExtractionOutput, FinancialSignal


@dataclass
class ExtractionMetrics:
    n_examples: int
    json_validity_rate: float
    event_type_f1: float
    sentiment_f1: float
    ticker_accuracy: float
    hallucination_rate: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_examples": self.n_examples,
            "json_validity_rate": round(self.json_validity_rate, 4),
            "event_type_f1": round(self.event_type_f1, 4),
            "sentiment_f1": round(self.sentiment_f1, 4),
            "ticker_accuracy": round(self.ticker_accuracy, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
        }


def evidence_in_source(signal: FinancialSignal, source_text: str) -> bool:
    """Hallucination check: is `evidence` a substring of the source?

    Loose, case-insensitive, whitespace-normalized substring match. A stricter
    NLI-based version lives in citation_faithfulness.py (RQ2).
    """
    norm_src = " ".join(source_text.lower().split())
    norm_ev = " ".join(signal.evidence.lower().split())
    return norm_ev in norm_src


def _macro_f1(pairs: list[tuple[str | None, str | None]]) -> float:
    """Compute macro-F1 over (gold, pred) categorical pairs.

    None values are treated as the literal class "<none>".
    """
    if not pairs:
        return 0.0

    def label(x: str | None) -> str:
        return x if x is not None else "<none>"

    classes = sorted({label(g) for g, _ in pairs} | {label(p) for _, p in pairs})
    f1s: list[float] = []
    for c in classes:
        tp = fp = fn = 0
        for g, p in pairs:
            if label(g) == c and label(p) == c:
                tp += 1
            elif label(p) == c and label(g) != c:
                fp += 1
            elif label(g) == c and label(p) != c:
                fn += 1
        if tp + fp == 0 or tp + fn == 0:
            f1s.append(0.0)
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1s.append(
            0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        )
    return sum(f1s) / len(f1s)


def _first_signal(out: ExtractionOutput) -> FinancialSignal | None:
    return out.signals[0] if out.signals else None


def evaluate(
    results: list[ExtractionResult],
    ground_truth: list[ExtractionOutput],
    sources: list[str],
) -> ExtractionMetrics:
    """Compute extraction metrics over aligned (prediction, gold, source) triples.

    Args:
        results: ExtractionResults (with diagnostics)
        ground_truth: gold ExtractionOutputs
        sources: original passages — used for hallucination check

    Returns:
        ExtractionMetrics
    """
    if not (len(results) == len(ground_truth) == len(sources)):
        raise ValueError("results, ground_truth, and sources must have equal length")

    n = len(results)
    if n == 0:
        return ExtractionMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0)

    json_valid_count = sum(1 for r in results if r.json_valid_first_try)

    event_pairs: list[tuple[str | None, str | None]] = []
    sentiment_pairs: list[tuple[str | None, str | None]] = []
    ticker_correct = 0
    halluc_count = 0
    halluc_denom = 0

    for r, gold, src in zip(results, ground_truth, sources, strict=True):
        pred = _first_signal(r.output)
        gold_sig = _first_signal(gold)

        gold_event = gold_sig.event_type.value if gold_sig else None
        pred_event = pred.event_type.value if pred else None
        event_pairs.append((gold_event, pred_event))

        gold_sent = gold_sig.sentiment.value if gold_sig else None
        pred_sent = pred.sentiment.value if pred else None
        sentiment_pairs.append((gold_sent, pred_sent))

        gold_ticker = gold_sig.ticker if gold_sig else None
        pred_ticker = pred.ticker if pred else None
        if gold_ticker == pred_ticker:
            ticker_correct += 1

        if pred is not None:
            halluc_denom += 1
            if not evidence_in_source(pred, src):
                halluc_count += 1

    return ExtractionMetrics(
        n_examples=n,
        json_validity_rate=json_valid_count / n,
        event_type_f1=_macro_f1(event_pairs),
        sentiment_f1=_macro_f1(sentiment_pairs),
        ticker_accuracy=ticker_correct / n,
        hallucination_rate=(halluc_count / halluc_denom) if halluc_denom else 0.0,
    )


def summary_table(metrics: ExtractionMetrics) -> str:
    """Pretty-print the metrics for CLI / logs."""
    rows = [
        ("Examples", metrics.n_examples),
        ("JSON validity rate", f"{metrics.json_validity_rate:.3f}"),
        ("Event-type macro-F1", f"{metrics.event_type_f1:.3f}"),
        ("Sentiment macro-F1", f"{metrics.sentiment_f1:.3f}"),
        ("Ticker accuracy", f"{metrics.ticker_accuracy:.3f}"),
        ("Hallucination rate", f"{metrics.hallucination_rate:.3f}"),
    ]
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"  {k.ljust(width)} : {v}" for k, v in rows)


# Convenience for the smoke script — counts what the model decided
def label_distribution(results: list[ExtractionResult]) -> dict[str, int]:
    dist: Counter[str] = Counter()
    for r in results:
        sig = _first_signal(r.output)
        dist[sig.event_type.value if sig else "<none>"] += 1
    return dict(dist)
