"""Validated data contracts for real training and evaluation corpora."""

from finops.data.training_records import (
    ExtractionTrainingRecord,
    PreferenceTrainingRecord,
    load_extraction_records,
    load_preference_records,
)

__all__ = [
    "ExtractionTrainingRecord",
    "PreferenceTrainingRecord",
    "load_extraction_records",
    "load_preference_records",
]
