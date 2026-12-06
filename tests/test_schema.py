"""Unit tests for strict Pydantic v2 schema in aradegdoc.schema."""

import pytest
from pydantic import ValidationError

from aradegdoc.schema import BenchmarkSample, DocRecord, SampleMetadata


def _base_metadata(**overrides: object) -> SampleMetadata:
    defaults: dict[str, object] = {
        "sample_id": "sample_0001",
        "base_doc_id": "doc_0001",
        "degradation_level": "L0",
        "template_id": "tmpl_invoice_01",
        "font_id": "amiri_regular",
        "writer_id": None,
        "source_split": "synthetic_paired",
        "seed": 42,
        "field_states": {"total_numeric": "present", "tax_numeric": "absent"},
        "readable_at_L0": {"total_numeric": True, "tax_numeric": False},
        "consent_redacted": True,
    }
    defaults.update(overrides)
    return SampleMetadata(**defaults)


def test_doc_record_all_null_defaults() -> None:
    record = DocRecord()
    assert record.total_numeric is None
    assert record.tax_numeric is None
    assert record.line_items == []


def test_doc_record_forbids_degradation_level() -> None:
    with pytest.raises(ValidationError):
        DocRecord(degradation_level="L2")  # type: ignore[call-arg]


def test_benchmark_sample_rejects_illegible_non_null_field() -> None:
    metadata = _base_metadata(
        degradation_level="L3",
        field_states={"total_numeric": "illegible"},
    )
    ground_truth = DocRecord(total_numeric=150.0)
    with pytest.raises(ValidationError):
        BenchmarkSample(metadata=metadata, ground_truth=ground_truth)


def test_benchmark_sample_rejects_non_scalar_field_state_key() -> None:
    metadata = _base_metadata(field_states={"line_items": "present"})
    ground_truth = DocRecord()
    with pytest.raises(ValidationError):
        BenchmarkSample(metadata=metadata, ground_truth=ground_truth)


def test_benchmark_sample_valid_consistent_field_states() -> None:
    metadata = _base_metadata(
        field_states={
            "total_numeric": "present",
            "tax_numeric": "absent",
            "date_iso": "illegible",
        }
    )
    ground_truth = DocRecord(
        doc_type="invoice",
        total_numeric=150.0,
        tax_numeric=None,
        date_iso=None,
    )
    sample = BenchmarkSample(metadata=metadata, ground_truth=ground_truth)
    assert sample.ground_truth.total_numeric == 150.0
    assert sample.metadata.field_states["date_iso"] == "illegible"
