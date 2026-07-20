"""Leakage-audited JSONL contracts for SFT and citation-preference data."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from finops.extraction.signal_schema import ExtractionOutput
from finops.llm_optimization.dpo_citation_alignment import PreferenceExample
from finops.llm_optimization.lora_finetune import SyntheticExample

_SPLITS = frozenset({"train", "dev", "test"})


@dataclass(frozen=True)
class ExtractionTrainingRecord:
    """One labeled passage with immutable provenance and a frozen split."""

    source_id: str
    passage: str
    gold: ExtractionOutput
    split: str
    provenance: dict[str, Any]

    def to_lora_example(self) -> SyntheticExample:
        """Convert the validated record to the training-loop interface."""
        return SyntheticExample(
            passage=self.passage,
            gold_json=self.gold.model_dump_json(),
        )


@dataclass(frozen=True)
class PreferenceTrainingRecord:
    """One citation preference pair with its supporting quote and split."""

    source_id: str
    prompt: str
    chosen: str
    rejected: str
    evidence_quote: str
    split: str
    provenance: dict[str, Any]

    def to_dpo_example(self) -> PreferenceExample:
        """Convert the validated record to the DPO training-loop interface."""
        return PreferenceExample(self.prompt, self.chosen, self.rejected)


def _rows(path: Path | str) -> list[tuple[int, dict[str, Any]]]:
    source = Path(path)
    out: list[tuple[int, dict[str, Any]]] = []
    for line_no, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_no}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{source}:{line_no}: expected a JSON object")
        out.append((line_no, row))
    if not out:
        raise ValueError(f"{source}: no JSONL records found")
    return out


def _required_text(row: dict[str, Any], key: str, path: Path | str, line_no: int) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}:{line_no}: {key!r} must be non-empty text")
    return value.strip()


def _split(row: dict[str, Any], path: Path | str, line_no: int) -> str:
    value = _required_text(row, "split", path, line_no).lower()
    if value not in _SPLITS:
        raise ValueError(f"{path}:{line_no}: split must be train, dev, or test")
    return value


def _check_leakage(records: list[Any], path: Path | str, text_attr: str) -> None:
    ids: set[str] = set()
    text_splits: dict[str, str] = {}
    for record in records:
        if record.source_id in ids:
            raise ValueError(f"{path}: duplicate source_id {record.source_id!r}")
        ids.add(record.source_id)
        normalized = " ".join(getattr(record, text_attr).lower().split())
        digest = hashlib.sha256(normalized.encode()).hexdigest()
        previous = text_splits.get(digest)
        if previous is not None and previous != record.split:
            raise ValueError(
                f"{path}: identical content appears in both {previous!r} and {record.split!r}"
            )
        text_splits[digest] = record.split


def load_extraction_records(path: Path | str) -> list[ExtractionTrainingRecord]:
    """Load extraction JSONL and reject schema, evidence, or split leakage."""
    records: list[ExtractionTrainingRecord] = []
    for line_no, row in _rows(path):
        source_id = _required_text(row, "source_id", path, line_no)
        passage = _required_text(row, "passage", path, line_no)
        try:
            gold = ExtractionOutput.model_validate(row.get("gold"))
        except ValidationError as exc:
            raise ValueError(f"{path}:{line_no}: invalid gold extraction: {exc}") from exc
        if gold.source_id != source_id:
            raise ValueError(f"{path}:{line_no}: gold.source_id must match source_id")
        normalized_passage = " ".join(passage.lower().split())
        for signal in gold.signals:
            evidence = " ".join(signal.evidence.lower().split())
            if evidence not in normalized_passage:
                raise ValueError(f"{path}:{line_no}: evidence is not verbatim in passage")
        provenance = row.get("provenance")
        if not isinstance(provenance, dict) or not provenance:
            raise ValueError(f"{path}:{line_no}: provenance must be a non-empty object")
        records.append(
            ExtractionTrainingRecord(
                source_id, passage, gold, _split(row, path, line_no), provenance
            )
        )
    _check_leakage(records, path, "passage")
    return records


def load_preference_records(path: Path | str) -> list[PreferenceTrainingRecord]:
    """Load preference JSONL and enforce explicit grounded chosen answers."""
    records: list[PreferenceTrainingRecord] = []
    for line_no, row in _rows(path):
        source_id = _required_text(row, "source_id", path, line_no)
        prompt = _required_text(row, "prompt", path, line_no)
        chosen = _required_text(row, "chosen", path, line_no)
        rejected = _required_text(row, "rejected", path, line_no)
        evidence = _required_text(row, "evidence_quote", path, line_no)
        if chosen == rejected:
            raise ValueError(f"{path}:{line_no}: chosen and rejected must differ")
        if evidence.lower() not in prompt.lower():
            raise ValueError(f"{path}:{line_no}: prompt must contain evidence_quote")
        provenance = row.get("provenance")
        if not isinstance(provenance, dict) or not provenance:
            raise ValueError(f"{path}:{line_no}: provenance must be a non-empty object")
        records.append(
            PreferenceTrainingRecord(
                source_id,
                prompt,
                chosen,
                rejected,
                evidence,
                _split(row, path, line_no),
                provenance,
            )
        )
    _check_leakage(records, path, "prompt")
    return records
