"""Phase 5 — vector-index quantization benchmark (RQ4).

CPU-friendly: FAISS Flat (fp32 baseline) vs. FAISS IVF-PQ + IVFADC variants
on a real BGE-small embedding of the SEC presets. Measures recall@k and
memory footprint per index variant.

Why this matters: the recall-vs-memory frontier dominates retrieval cost at
production scale (a 10⁷-doc store at fp32 is ~30 GB; at PQ-x16 it's ~2 GB).
The TurboQuant-inspired family of compressors targets this exact regime —
[Google Research blog](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)
reports up to 8× attention-logit and KV speedups, and similar wins on
vector-search compression.

This Phase-5 module implements the *measurement* side cleanly so a TurboQuant
research-grade indexer can drop in as a new variant later.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger


@dataclass
class VectorIndexRow:
    config: str
    n_docs: int
    n_queries: int
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float
    bytes_per_vector: int
    total_index_bytes: int
    p50_query_ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_corpus_and_queries() -> tuple[list[str], list[tuple[str, list[int]]]]:
    """Return (corpus, queries) where each query has a list of gold doc indexes."""
    corpus = [
        "Apple Inc. lowered gross margin guidance for Q4 due to higher input costs.",
        "Microsoft raised revenue guidance for fiscal Q3 citing strong cloud growth.",
        "Nvidia disclosed supply-chain risk affecting GPU shipments.",
        "Alphabet faces an antitrust complaint over default-search-engine placement.",
        "Amazon announced a same-day delivery tier in 12 additional metros.",
        "Tesla cut prices on Model Y in three core markets to lift Q4 deliveries.",
        "Meta unveiled a new AI infrastructure initiative for Q4.",
        "Boeing posted a quarterly loss tied to 737 MAX delivery delays.",
        "JPMorgan beat earnings on net interest income; raised FY guidance.",
        "Pfizer flagged margin pressure from generic competition in oncology.",
        "Intel announced a foundry-services expansion to Tower Semiconductor.",
        "Coca-Cola guided for low-single-digit organic revenue growth in 2026.",
        "Disney raised streaming-tier prices for ad-free plans by 7%.",
        "ExxonMobil reported supply-chain disruptions affecting LNG output.",
        "Visa cited foreign-exchange headwinds in the Q4 earnings outlook.",
        "Cisco lowered its FY guidance citing weaker enterprise demand.",
    ]
    queries: list[tuple[str, list[int]]] = [
        ("apple margin guidance", [0]),
        ("microsoft cloud growth guidance", [1]),
        ("nvidia supply chain", [2]),
        ("antitrust complaint", [3]),
        ("amazon delivery announcement", [4]),
        ("tesla model y price cuts", [5]),
        ("meta ai infrastructure", [6]),
        ("boeing 737 max delays", [7]),
        ("jpmorgan earnings beat", [8]),
        ("pfizer margin pressure", [9]),
        ("intel foundry expansion", [10]),
        ("coca-cola revenue guidance", [11]),
        ("disney streaming price increase", [12]),
        ("exxon lng supply chain", [13]),
        ("visa foreign exchange", [14]),
        ("cisco enterprise demand guidance", [15]),
    ]
    return corpus, queries


def _embed(corpus: list[str], queries: list[str]) -> tuple[np.ndarray, np.ndarray]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    doc_embs = model.encode(
        corpus, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    q_embs = model.encode(
        queries, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    return doc_embs.astype(np.float32, copy=False), q_embs.astype(np.float32, copy=False)


def _measure_recall(
    index, q_embs: np.ndarray, gold: list[list[int]], top_k: int = 10
) -> tuple[float, float, float, float]:
    """Returns (recall@5, recall@10, mrr@10, p50_query_ms)."""
    timings_ms: list[float] = []
    recall5_sum = 0.0
    recall10_sum = 0.0
    mrr_sum = 0.0
    n = len(q_embs)

    for q, g in zip(q_embs, gold, strict=True):
        q_arr = q.reshape(1, -1).astype(np.float32, copy=False)
        t0 = time.perf_counter()
        _, idxs = index.search(q_arr, top_k)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        retrieved = idxs[0].tolist()
        gold_set = set(g)
        recall5_sum += len(set(retrieved[:5]) & gold_set) / max(1, len(gold_set))
        recall10_sum += len(set(retrieved[:10]) & gold_set) / max(1, len(gold_set))
        for rank, doc_idx in enumerate(retrieved, start=1):
            if doc_idx in gold_set:
                mrr_sum += 1.0 / rank
                break

    p50 = statistics.median(timings_ms) if timings_ms else 0.0
    return recall5_sum / n, recall10_sum / n, mrr_sum / n, p50


def _bytes_per_vec(config: str, dim: int) -> int:
    """Approx bytes-per-vector for each variant. faiss code-size depends on M (subquantizers)."""
    if config == "flat_fp32":
        return dim * 4
    if config == "scalar_int8":
        return dim  # 1 byte per dim
    if config == "ivfpq_m8":
        return 8  # 8 codebook bytes per vector
    if config == "ivfpq_m16":
        return 16
    if config == "ivfpq_m32":
        return 32
    return dim * 4


def _expand_corpus(base: list[str], target_size: int = 320) -> list[str]:
    """Repeat the base corpus with light templated suffixes so IVF-PQ has
    enough training points (PQ requires ≥256 examples per codebook).

    Returns up to ``target_size`` docs whose first ``len(base)`` entries are
    the original gold docs; the rest are paraphrases used as background
    chaff that the queries do *not* point to.
    """
    suffixes = [
        "",
        " — Q1 update",
        " — Q2 update",
        " — Q3 update",
        " — analyst note",
        " — press release",
        " — investor relations memo",
        " — earnings prep doc",
    ]
    out: list[str] = []
    while len(out) < target_size:
        for s in suffixes:
            for d in base:
                out.append(d + s)
                if len(out) >= target_size:
                    break
            if len(out) >= target_size:
                break
    return out[:target_size]


def run_vector_quant_bench(
    *,
    out_dir: Path | str = "docs/results",
) -> list[VectorIndexRow]:
    try:
        import faiss  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise ImportError("faiss-cpu required.") from e

    base_corpus, queries_raw = _build_corpus_and_queries()
    # Expand to 320 docs so IVF-PQ has enough training points. The first
    # len(base_corpus) entries are the originals, so gold indexes are unchanged.
    corpus = _expand_corpus(base_corpus, target_size=320)
    queries = [q for q, _ in queries_raw]
    gold = [g for _, g in queries_raw]

    logger.info(f"embedding {len(corpus)} docs + {len(queries)} queries (BGE-small)")
    doc_embs, q_embs = _embed(corpus, queries)
    dim = doc_embs.shape[1]

    rows: list[VectorIndexRow] = []

    # 1) Flat fp32 baseline (inner product over normalized vecs == cosine)
    flat = faiss.IndexFlatIP(dim)
    flat.add(doc_embs)
    r5, r10, mrr, p50 = _measure_recall(flat, q_embs, gold)
    rows.append(
        VectorIndexRow(
            config="flat_fp32",
            n_docs=len(corpus),
            n_queries=len(queries),
            recall_at_5=r5,
            recall_at_10=r10,
            mrr_at_10=mrr,
            bytes_per_vector=_bytes_per_vec("flat_fp32", dim),
            total_index_bytes=_bytes_per_vec("flat_fp32", dim) * len(corpus),
            p50_query_ms=p50,
        )
    )

    # 2) Scalar Quantizer (int8) — no training needed, ~4× memory reduction
    try:
        sq = faiss.IndexScalarQuantizer(
            dim, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
        )
        sq.train(doc_embs)
        sq.add(doc_embs)
        r5, r10, mrr, p50 = _measure_recall(sq, q_embs, gold)
        rows.append(
            VectorIndexRow(
                config="scalar_int8",
                n_docs=len(corpus),
                n_queries=len(queries),
                recall_at_5=r5,
                recall_at_10=r10,
                mrr_at_10=mrr,
                bytes_per_vector=_bytes_per_vec("scalar_int8", dim),
                total_index_bytes=_bytes_per_vec("scalar_int8", dim) * len(corpus),
                p50_query_ms=p50,
            )
        )
    except Exception as exc:
        logger.warning(f"scalar_int8 failed: {exc}")

    # 3) IVF-PQ variants — (nlist, m) tuples
    # nlist=√N ≈ 18 for 320 docs; m must divide dim (384 for BGE-small).
    ivf_variants = [
        ("ivfpq_m8", 16, 8),  # 8 sub-quantizers   →  8 bytes/vec  (48× compression)
        ("ivfpq_m16", 16, 16),  # 16 sub-quantizers  → 16 bytes/vec  (24× compression)
        ("ivfpq_m32", 16, 32),  # 32 sub-quantizers  → 32 bytes/vec  (12× compression)
    ]
    for config, nlist, m in ivf_variants:
        try:
            quantizer = faiss.IndexFlatIP(dim)
            ivf = faiss.IndexIVFPQ(quantizer, dim, nlist, m, 8)  # 8 bits per sub-quantizer
            ivf.cp.min_points_per_centroid = 1
            ivf.train(doc_embs)
            ivf.add(doc_embs)
            ivf.nprobe = nlist  # exhaustive search across all clusters
            r5, r10, mrr, p50 = _measure_recall(ivf, q_embs, gold)
            rows.append(
                VectorIndexRow(
                    config=config,
                    n_docs=len(corpus),
                    n_queries=len(queries),
                    recall_at_5=r5,
                    recall_at_10=r10,
                    mrr_at_10=mrr,
                    bytes_per_vector=_bytes_per_vec(config, dim),
                    total_index_bytes=_bytes_per_vec(config, dim) * len(corpus),
                    p50_query_ms=p50,
                )
            )
        except Exception as exc:
            logger.warning(f"variant {config} failed: {exc}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase5_vector_quant.json").write_text(
        json.dumps([r.as_dict() for r in rows], indent=2)
    )

    md = ["# Phase 5 — vector-index quantization (CPU FAISS)\n"]
    md.append(
        "| Config | Docs | Queries | Recall@5 | Recall@10 | MRR@10 | Bytes/vec | Index size | Query p50 (ms) |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        md.append(
            f"| {r.config} | {r.n_docs} | {r.n_queries} | {r.recall_at_5:.2f} | "
            f"{r.recall_at_10:.2f} | {r.mrr_at_10:.2f} | {r.bytes_per_vector} | "
            f"{r.total_index_bytes:,} | {r.p50_query_ms:.2f} |"
        )
    (out_dir / "phase5_vector_quant.md").write_text("\n".join(md) + "\n")

    return rows


def main() -> int:
    rows = run_vector_quant_bench()
    for r in rows:
        logger.info(
            f"  {r.config:<14} recall@5={r.recall_at_5:.2f} "
            f"recall@10={r.recall_at_10:.2f} bytes/vec={r.bytes_per_vector} "
            f"p50={r.p50_query_ms:.2f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
