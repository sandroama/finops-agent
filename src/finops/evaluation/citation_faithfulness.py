"""Citation-faithfulness evaluation.

The Phase-1 heuristic version: decompose each generated answer into atomic
claims and check whether every claim is supported by the cited evidence.
"Supported" here means a substantial token-level overlap between the claim
and the evidence (after stop-word / punctuation removal).

Phase 5 swaps in a real DeBERTa-v3-MNLI verifier behind the same interface;
the public functions stay identical.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "by",
        "from",
        "as",
        "into",
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "their",
        "they",
        "them",
        "we",
        "our",
        "us",
        "you",
        "he",
        "she",
        "his",
        "her",
        "had",
        "have",
        "has",
        "do",
        "does",
        "did",
        "will",
        "would",
        "should",
        "could",
        "may",
        "might",
        "can",
    }
)


@dataclass(frozen=True)
class Claim:
    """An atomic claim extracted from a generated answer."""

    text: str


@dataclass(frozen=True)
class VerifiedClaim:
    claim: Claim
    supported: bool
    coverage_ratio: (
        float  # |claim_content_tokens ∩ evidence_content_tokens| / |claim_content_tokens|
    )
    missing_tokens: list[str]


@dataclass(frozen=True)
class FaithfulnessReport:
    n_claims: int
    n_supported: int
    claim_support_rate: float  # = n_supported / n_claims
    unsupported_claim_rate: float  # = 1 - claim_support_rate
    citation_precision: (
        float  # share of *cited* claims that were supported (=claim_support_rate at this layer)
    )
    verified: list[VerifiedClaim]

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_claims": self.n_claims,
            "n_supported": self.n_supported,
            "claim_support_rate": round(self.claim_support_rate, 4),
            "unsupported_claim_rate": round(self.unsupported_claim_rate, 4),
            "citation_precision": round(self.citation_precision, 4),
        }


def _content_tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOPWORDS}


def split_into_claims(answer: str) -> list[Claim]:
    """Split an LLM answer into atomic claims by sentence boundary.

    Cheap heuristic: split on terminal punctuation followed by a capital. Phase
    5 will swap this for an LLM-based decomposer; the function signature stays.
    """
    if not answer.strip():
        return []
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(answer) if p.strip()]
    return [Claim(text=p) for p in parts]


def verify_claim(claim: Claim, evidence: str, *, threshold: float = 0.5) -> VerifiedClaim:
    """Heuristic claim verification by token-overlap.

    Returns ``supported=True`` iff ``coverage_ratio ≥ threshold``.
    """
    claim_tokens = _content_tokens(claim.text)
    if not claim_tokens:
        return VerifiedClaim(claim=claim, supported=True, coverage_ratio=1.0, missing_tokens=[])
    evidence_tokens = _content_tokens(evidence)
    overlap = claim_tokens & evidence_tokens
    coverage = len(overlap) / len(claim_tokens)
    missing = sorted(claim_tokens - evidence_tokens)
    return VerifiedClaim(
        claim=claim,
        supported=coverage >= threshold,
        coverage_ratio=coverage,
        missing_tokens=missing,
    )


def verify_answer(
    answer: str,
    evidence: str,
    *,
    threshold: float = 0.5,
) -> FaithfulnessReport:
    """End-to-end citation-faithfulness evaluation for one (answer, evidence) pair.

    Args:
        answer: free-text LLM answer
        evidence: concatenated evidence text the model claims to be using
        threshold: per-claim coverage threshold for ``supported``

    Returns:
        ``FaithfulnessReport`` with per-claim verdicts and aggregate rates.
    """
    claims = split_into_claims(answer)
    verified = [verify_claim(c, evidence, threshold=threshold) for c in claims]
    n = len(verified)
    n_supported = sum(1 for v in verified if v.supported)
    rate = (n_supported / n) if n else 0.0
    return FaithfulnessReport(
        n_claims=n,
        n_supported=n_supported,
        claim_support_rate=rate,
        unsupported_claim_rate=1.0 - rate if n else 0.0,
        citation_precision=rate,
        verified=verified,
    )


def summary_table(report: FaithfulnessReport) -> str:
    rows = [
        ("Claims", report.n_claims),
        ("Supported", report.n_supported),
        ("Claim support rate", f"{report.claim_support_rate:.3f}"),
        ("Unsupported-claim rate", f"{report.unsupported_claim_rate:.3f}"),
        ("Citation precision", f"{report.citation_precision:.3f}"),
    ]
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"  {k.ljust(width)} : {v}" for k, v in rows)
