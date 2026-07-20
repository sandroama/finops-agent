"""Tests for the Phase-1 citation-faithfulness heuristic verifier."""

from finops.evaluation.citation_faithfulness import (
    split_into_claims,
    verify_answer,
    verify_claim,
)


def test_split_into_claims_basic():
    answer = "Revenue increased. Margin guidance lowered. Demand softened."
    claims = split_into_claims(answer)
    assert len(claims) == 3
    assert claims[0].text == "Revenue increased."


def test_verify_claim_supported_when_overlap_high():
    from finops.evaluation.citation_faithfulness import Claim

    c = Claim(text="Apple lowered its gross margin guidance for Q4.")
    evidence = "Apple lowered its gross margin guidance for the upcoming quarter."
    v = verify_claim(c, evidence, threshold=0.5)
    assert v.supported is True
    assert v.coverage_ratio >= 0.5


def test_verify_claim_unsupported_when_evidence_unrelated():
    from finops.evaluation.citation_faithfulness import Claim

    c = Claim(text="Apple acquired Beats Electronics.")
    evidence = "Microsoft raised its cloud revenue guidance."
    v = verify_claim(c, evidence, threshold=0.5)
    assert v.supported is False
    assert v.coverage_ratio < 0.5


def test_verify_answer_aggregates_metrics():
    answer = "Apple lowered margin guidance. Apple acquired Beats Electronics in a prior year."
    evidence = "Apple lowered margin guidance for Q4."
    report = verify_answer(answer, evidence, threshold=0.5)
    assert report.n_claims == 2
    # First claim supported; second unsupported
    assert report.n_supported == 1
    assert report.unsupported_claim_rate == 0.5
