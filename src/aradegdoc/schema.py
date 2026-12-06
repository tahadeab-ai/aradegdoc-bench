"""Strict Pydantic v2 schema definitions for AraDegDoc-Bench."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

FieldState = Literal["present", "absent", "illegible"]
DegradationLevel = Literal["L0", "L1", "L2", "L3"]
DocType = Literal["invoice", "receipt", "hybrid_form"]
CurrencyCode = Literal["SAR", "YER", "AED", "USD", "OTHER"]


class LineItem(BaseModel):
    """Single line item extracted from a document."""

    model_config = ConfigDict(extra="forbid")

    description: str | None = None
    qty: float | None = None
    unit_price: float | None = None
    line_total: float | None = None


class DocRecord(BaseModel):
    """Model generation target; strictly excludes degradation_level and metadata."""

    model_config = ConfigDict(extra="forbid")

    doc_type: DocType | None = None
    vendor_or_org: str | None = None
    document_id: str | None = None
    date_raw: str | None = Field(
        default=None,
        description=(
            "Verbatim date string as printed/written, preserving Arabic-Indic or Western digits."
        ),
    )
    date_iso: str | None = Field(
        default=None,
        description=(
            "Gregorian ISO date YYYY-MM-DD; if Hijri-only and unconvertible or ambiguous, "
            "return null."
        ),
    )
    currency: CurrencyCode | None = None
    total_raw: str | None = None
    total_numeric: float | None = None
    tax_numeric: float | None = None
    has_handwriting: bool | None = None
    handwritten_note: str | None = None
    line_items: list[LineItem] = Field(default_factory=list)


_SCALAR_DOC_FIELDS: frozenset[str] = frozenset(DocRecord.model_fields.keys()) - {"line_items"}


class SampleMetadata(BaseModel):
    """Benchmark sample metadata, strictly separated from DocRecord."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    base_doc_id: str
    degradation_level: DegradationLevel
    template_id: str
    font_id: str
    writer_id: str | None = None
    source_split: Literal[
        "synthetic_paired", "real_handwritten", "coru", "misraj", "ledgerlens"
    ]
    seed: int | None = None
    field_states: dict[str, FieldState]
    readable_at_L0: dict[str, bool]
    occluder_bboxes: dict[str, tuple[int, int, int, int]] = Field(default_factory=dict)
    consent_redacted: bool = True


class BenchmarkSample(BaseModel):
    """Combined benchmark sample pairing metadata with ground-truth DocRecord."""

    model_config = ConfigDict(extra="forbid")

    metadata: SampleMetadata
    ground_truth: DocRecord

    @model_validator(mode="after")
    def _validate_field_states_consistency(self) -> BenchmarkSample:
        """Ensure field_states keys are scalar DocRecord fields and consistent with nullability."""
        for key, state in self.metadata.field_states.items():
            if key not in _SCALAR_DOC_FIELDS:
                raise ValueError(
                    f"Invalid field_states key {key!r}: must be a scalar field of DocRecord."
                )
            if state in ("absent", "illegible") and getattr(self.ground_truth, key) is not None:
                raise ValueError(
                    f"Field {key!r} is marked {state!r} in field_states, "
                    f"but ground_truth.{key} is not None."
                )
        return self
