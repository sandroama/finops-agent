"""Installed CLI and leakage-audited training-data contract tests."""

from __future__ import annotations

import json

import pytest

from finops.cli.eval import main as eval_main
from finops.cli.extract import main as extract_main
from finops.cli.ingest import build_parser as ingest_parser
from finops.data.training_records import load_extraction_records, load_preference_records


def _gold(source_id: str, evidence: str) -> dict:
    return {
        "source_id": source_id,
        "signals": [
            {
                "ticker": "AAPL",
                "event_type": "margin_pressure",
                "sentiment": "negative",
                "evidence": evidence,
                "confidence": 0.9,
            }
        ],
    }


def test_installed_extract_cli_emits_json(capsys):
    assert extract_main(["--text", "AAPL lowered margin guidance.", "--source-id", "x"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["output"]["source_id"] == "x"
    assert payload["diagnostics"]["backend"] == "mock"


def test_ingest_parser_is_available_without_network():
    args = ingest_parser().parse_args(["AAPL", "--form", "8-K", "--limit", "1"])
    assert args.tickers == ["AAPL"]
    assert args.forms == ["8-K"]


def test_extraction_records_reject_cross_split_duplicates(tmp_path):
    path = tmp_path / "records.jsonl"
    rows = []
    for source_id, split in (("a", "train"), ("b", "test")):
        rows.append(
            {
                "source_id": source_id,
                "passage": "AAPL lowered margin guidance.",
                "gold": _gold(source_id, "lowered margin guidance"),
                "split": split,
                "provenance": {"dataset": "fixture"},
            }
        )
    path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="identical content"):
        load_extraction_records(path)


def test_preference_records_require_grounded_prompt(tmp_path):
    path = tmp_path / "prefs.jsonl"
    path.write_text(
        json.dumps(
            {
                "source_id": "a",
                "prompt": "Unrelated passage",
                "chosen": "Grounded answer [a]",
                "rejected": "Unsupported answer [a]",
                "evidence_quote": "margin declined",
                "split": "train",
                "provenance": {"dataset": "fixture"},
            }
        )
    )
    with pytest.raises(ValueError, match="contain evidence_quote"):
        load_preference_records(path)


def _write_rows(tmp_path, rows) -> str:
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return str(path)


def test_extraction_records_reject_non_verbatim_evidence(tmp_path):
    row = {
        "source_id": "a",
        "passage": "AAPL lowered margin guidance.",
        "gold": _gold("a", "raised margin guidance"),
        "split": "train",
        "provenance": {"dataset": "fixture"},
    }
    with pytest.raises(ValueError, match="verbatim"):
        load_extraction_records(_write_rows(tmp_path, [row]))


def test_extraction_evidence_match_is_case_and_whitespace_normalized(tmp_path):
    row = {
        "source_id": "a",
        "passage": "AAPL  Lowered\n Margin   Guidance today.",
        "gold": _gold("a", "lowered margin guidance"),
        "split": "train",
        "provenance": {"dataset": "fixture"},
    }
    records = load_extraction_records(_write_rows(tmp_path, [row]))
    assert records[0].split == "train"
    # Conversion to the training-loop interface preserves the validated gold.
    example = records[0].to_lora_example()
    assert json.loads(example.gold_json)["source_id"] == "a"


def test_extraction_records_reject_duplicate_source_id(tmp_path):
    rows = [
        {
            "source_id": "a",
            "passage": passage,
            "gold": _gold("a", passage),
            "split": "train",
            "provenance": {"dataset": "fixture"},
        }
        for passage in ("AAPL lowered margin guidance.", "AAPL raised margin guidance.")
    ]
    with pytest.raises(ValueError, match="duplicate source_id"):
        load_extraction_records(_write_rows(tmp_path, rows))


def test_extraction_records_reject_gold_source_id_mismatch(tmp_path):
    row = {
        "source_id": "a",
        "passage": "AAPL lowered margin guidance.",
        "gold": _gold("other", "lowered margin guidance"),
        "split": "train",
        "provenance": {"dataset": "fixture"},
    }
    with pytest.raises(ValueError, match="must match source_id"):
        load_extraction_records(_write_rows(tmp_path, [row]))


def test_extraction_records_reject_unknown_split(tmp_path):
    row = {
        "source_id": "a",
        "passage": "AAPL lowered margin guidance.",
        "gold": _gold("a", "lowered margin guidance"),
        "split": "validation",
        "provenance": {"dataset": "fixture"},
    }
    with pytest.raises(ValueError, match="split must be"):
        load_extraction_records(_write_rows(tmp_path, [row]))


def test_preference_records_reject_identical_chosen_rejected(tmp_path):
    path = tmp_path / "prefs.jsonl"
    path.write_text(
        json.dumps(
            {
                "source_id": "a",
                "prompt": "Margin declined per the filing.",
                "chosen": "Same answer [a]",
                "rejected": "Same answer [a]",
                "evidence_quote": "margin declined",
                "split": "train",
                "provenance": {"dataset": "fixture"},
            }
        )
    )
    with pytest.raises(ValueError, match="must differ"):
        load_preference_records(path)


def test_preference_records_convert_to_dpo_examples(tmp_path):
    path = tmp_path / "prefs.jsonl"
    path.write_text(
        json.dumps(
            {
                "source_id": "a",
                "prompt": "Margin declined per the filing [AAPL_10K p.14].",
                "chosen": "Margin declined [AAPL_10K p.14].",
                "rejected": "Margin improved [AAPL_10K p.14].",
                "evidence_quote": "Margin declined",
                "split": "test",
                "provenance": {"dataset": "fixture", "version": "1"},
            }
        )
    )
    records = load_preference_records(path)
    example = records[0].to_dpo_example()
    assert example.prompt == records[0].prompt
    assert example.chosen != example.rejected


def test_eval_cli_runs_frozen_split(tmp_path, capsys):
    path = tmp_path / "records.jsonl"
    passage = "AAPL lowered gross margin guidance."
    path.write_text(
        json.dumps(
            {
                "source_id": "a",
                "passage": passage,
                "gold": _gold("a", passage),
                "split": "test",
                "provenance": {"dataset": "fixture", "version": "1"},
            }
        )
    )
    assert eval_main([str(path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["split"] == "test"
    assert payload["metrics"]["n_examples"] == 1
