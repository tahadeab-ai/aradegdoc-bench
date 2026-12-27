"""Comprehensive CPU-only audit and hardening tests for AraDegDoc-Bench."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from aradegdoc.analysis.eval_report import build_evaluation_report, render_report_markdown
from aradegdoc.analysis.field_errors import SCALAR_FIELDS as AUDIT_SCALAR_FIELDS
from aradegdoc.analysis.field_errors import audit_field_errors
from aradegdoc.analysis.paired_bootstrap import paired_cluster_bootstrap
from aradegdoc.eval.metrics import SCALAR_FIELDS, aggregate_scores, score_sample, values_match
from aradegdoc.eval.normalization import (
    extract_digit_runs,
    has_numeral_script_mismatch,
    normalize_arabic_text,
)
from aradegdoc.schema import BenchmarkSample, DocRecord, SampleMetadata
from aradegdoc.synth.smoke_20 import generate_smoke_20
from aradegdoc.synth.splits import assign_disjoint_splits, verify_zero_leakage


def _make_sample(
    sample_id: str = "s1",
    base_doc_id: str = "doc1",
    degradation_level: str = "L0",
    template_id: str = "tmpl_01",
    field_states: dict[str, str] | None = None,
    **gt_kwargs: object,
) -> BenchmarkSample:
    gt = DocRecord(**gt_kwargs)  # type: ignore[arg-type]
    if field_states is None:
        field_states = {
            f: ("present" if getattr(gt, f) is not None else "absent") for f in SCALAR_FIELDS
        }
    readable_at_l0 = {f: (st == "present") for f, st in field_states.items()}
    meta = SampleMetadata(
        sample_id=sample_id,
        base_doc_id=base_doc_id,
        degradation_level=degradation_level,  # type: ignore[arg-type]
        template_id=template_id,
        font_id="amiri",
        writer_id=None,
        source_split="synthetic_paired",
        seed=42,
        field_states=field_states,  # type: ignore[arg-type]
        readable_at_L0=readable_at_l0,
        consent_redacted=True,
    )
    return BenchmarkSample(metadata=meta, ground_truth=gt)


# ---------------------------------------------------------------------------
# 1. Metric & Arabic normalization edge cases
# ---------------------------------------------------------------------------


def test_normalization_edge_cases() -> None:
    assert normalize_arabic_text("") == ""
    assert normalize_arabic_text("   \t\n  ") == ""
    # Diacritics, tatweel, Alef variants, Ta Marbuta, Alef Maksura, extra spaces
    assert normalize_arabic_text("  إِدَارَةُ\tـالْمُسْتَشْفَى  ") == "اداره المستشفي"
    # Mixed punctuation & Arabic-Indic digits preserved
    assert normalize_arabic_text("فاتورة: رقم ١٢٣/45") == "فاتوره: رقم ١٢٣/45"


def test_digit_runs_and_script_mismatch_edge_cases() -> None:
    assert extract_digit_runs("") == []
    assert extract_digit_runs("لا توجد أرقام") == []
    assert extract_digit_runs("١٢/05/٢٠٢٦") == ["١٢", "05", "٢٠٢٦"]

    assert has_numeral_script_mismatch(None, "123") is False
    assert has_numeral_script_mismatch("123", None) is False
    assert has_numeral_script_mismatch("abc", "def") is False
    assert has_numeral_script_mismatch("١٢٣", "١٢٣") is False
    assert has_numeral_script_mismatch("123", "123") is False
    assert has_numeral_script_mismatch("١٢٣٫٤٥", "123.45") is True
    assert has_numeral_script_mismatch("٢٠٢٦/٠٣/٠١", "2026/03/01") is True
    # Different numeric values do not count as pure script mismatch
    assert has_numeral_script_mismatch("١٢٣", "999") is False


def test_values_match_float_bool_and_fuzzy_edge_cases() -> None:
    assert values_match("total_numeric", 100.0, 100.005) is True
    assert values_match("total_numeric", 100.0, 100.05) is False
    assert values_match("total_numeric", 100.0, True) is False
    assert values_match("total_numeric", math.nan, math.nan) is False
    assert values_match("total_numeric", math.inf, math.inf) is False
    assert values_match("has_handwriting", True, True) is True
    assert values_match("has_handwriting", True, 1) is False
    assert values_match("doc_type", "invoice", "  invoice  ") is True
    assert values_match("vendor_or_org", "مَطْعَمُ الأَمَلِ", "مطعم الامل") is True
    assert values_match("vendor_or_org", "شركة أ", "") is False


def test_score_sample_empty_prediction_and_aggregate_empty_list() -> None:
    sample = _make_sample(doc_type="invoice", total_numeric=50.0)
    res_empty = score_sample(sample, "")
    assert res_empty["json_parse_ok"] is False
    assert res_empty["schema_valid_ok"] is False
    assert res_empty["tp"] == 0
    assert res_empty["fn"] == 2

    res_list = score_sample(sample, "[]")
    assert res_list["json_parse_ok"] is False
    assert res_list["schema_valid_ok"] is False

    # Repetition detection triggers on >= 4 repeats of a 20-char span
    rep = '{"vendor_or_org": "' + ("أبجد هوز حطي كلمن سع" * 5) + '"}'
    res_rep = score_sample(sample, rep)
    assert res_rep["repetition_detected"] is True

    # Division-by-zero safety on empty batch
    empty_agg = aggregate_scores([])
    assert empty_agg["kv_f1"] == 0.0
    assert empty_agg["precision"] == 0.0
    assert empty_agg["recall"] == 0.0
    assert empty_agg["json_parse_rate"] == 0.0
    assert empty_agg["over_extraction_rate_overall"] == 0.0


# ---------------------------------------------------------------------------
# 2. Schema integrity & zero-leakage / duplicate checks
# ---------------------------------------------------------------------------


def test_audit_scalar_fields_match_frozen_eval_exactly() -> None:
    """Regression test: field_errors.py must never drift from eval.metrics.SCALAR_FIELDS."""
    assert list(AUDIT_SCALAR_FIELDS) == list(SCALAR_FIELDS)


def test_schema_rejects_extra_fields_and_invalid_currency() -> None:
    with pytest.raises(ValidationError):
        DocRecord.model_validate({"currency": "EUR"})
    with pytest.raises(ValidationError):
        DocRecord.model_validate({"unexpected_key": 123})


def test_zero_leakage_catches_vendor_and_template_overlap() -> None:
    s1 = _make_sample("a_L0", "a", template_id="t1", vendor_or_org="شركة ١")
    s2 = _make_sample("b_L0", "b", template_id="t2", vendor_or_org="شركة ١")
    with pytest.raises(AssertionError, match="vendor_or_org"):
        verify_zero_leakage({"train": [s1], "test": [s2]})

    s3 = _make_sample("c_L0", "c", template_id="t1", vendor_or_org="شركة ٢")
    with pytest.raises(AssertionError, match="template_id"):
        verify_zero_leakage({"train": [s1], "test": [s3]})

    # Connected component assignment keeps shared vendors/templates together
    splits = assign_disjoint_splits([s1, s2, s3], train_ratio=0.6, val_ratio=0.2, seed=42)
    verify_zero_leakage(splits)


# ---------------------------------------------------------------------------
# 3. field_errors & paired_cluster_bootstrap hardening
# ---------------------------------------------------------------------------


def test_field_errors_counts_real_docrecord_fields_and_missing(tmp_path: Path) -> None:
    s1 = _make_sample(
        "s1",
        "d1",
        doc_type="invoice",
        vendor_or_org="شركة النور",
        total_numeric=100.0,
        tax_numeric=15.0,
        has_handwriting=True,
        handwritten_note="عاجل",
    )
    s2 = _make_sample("s2", "d2", doc_type="receipt", total_numeric=20.0)
    samples_path = tmp_path / "samples.jsonl"
    preds_path = tmp_path / "preds.jsonl"

    samples_path.write_text(
        "\n".join(s.model_dump_json() for s in (s1, s2)) + "\n",
        encoding="utf-8",
    )
    preds_path.write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "prediction": json.dumps(
                    {
                        "doc_type": "invoice",
                        "vendor_or_org": "شركة النور",
                        "total_numeric": 100.0,
                        "tax_numeric": 15.0,
                        "has_handwriting": True,
                        "handwritten_note": "عاجل",
                    },
                    ensure_ascii=False,
                ),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    report = audit_field_errors(samples_path, preds_path)
    assert report["num_samples"] == 2
    assert report["schema_validation_audit"]["missing_predictions"] == 1
    assert report["schema_validation_audit"]["json_parse_failures"] == 0
    assert report["per_field"]["doc_type"]["gt_present_count"] == 2
    assert report["per_field"]["doc_type"]["tp"] == 1
    assert report["per_field"]["doc_type"]["fn"] == 1
    assert report["per_field"]["vendor_or_org"]["exact_match"] == 1
    assert report["per_field"]["total_numeric"]["exact_match"] == 1
    assert report["per_field"]["has_handwriting"]["exact_match"] == 1
    assert report["per_field"]["handwritten_note"]["exact_match"] == 1
    assert report["per_field"]["doc_type"]["unannotated_in_source"] is False


def test_paired_cluster_bootstrap_order_invariant_and_validates_inputs() -> None:
    cids = ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4"]
    new_f1 = [0.8, 0.9, 0.7, 0.8, 0.85, 0.9, 0.75, 0.8]
    base_f1 = [0.5, 0.6, 0.4, 0.5, 0.55, 0.6, 0.45, 0.5]

    out_fwd = paired_cluster_bootstrap(cids, new_f1, base_f1, n_replicates=300, seed=7)
    out_rev = paired_cluster_bootstrap(
        list(reversed(cids)),
        list(reversed(new_f1)),
        list(reversed(base_f1)),
        n_replicates=300,
        seed=7,
    )
    assert out_fwd == out_rev

    with pytest.raises(ValueError, match="n_replicates"):
        paired_cluster_bootstrap(cids, new_f1, base_f1, n_replicates=0, seed=7)


# ---------------------------------------------------------------------------
# 4. End-to-end dry-run of evaluation + standardized report pipeline
# ---------------------------------------------------------------------------


def test_end_to_end_eval_report_dry_run(tmp_path: Path) -> None:
    samples = generate_smoke_20(tmp_path, seed=42)
    predictions: dict[str, str] = {}
    for i, s in enumerate(samples):
        if i == 0:
            predictions[s.metadata.sample_id] = "not valid json"
        elif i == 1:
            predictions[s.metadata.sample_id] = json.dumps({"unknown_key": 1})
        elif i == 2:
            # Flip Arabic-Indic digits to Western if present
            raw = s.ground_truth.model_dump_json()
            predictions[s.metadata.sample_id] = raw.replace("١٢٥٠", "1250")
        else:
            predictions[s.metadata.sample_id] = s.ground_truth.model_dump_json()

    report = build_evaluation_report(
        samples,
        predictions,
        run_name="dry_run_smoke20",
        model_id="cpu-mock",
        split="smoke_20",
        bootstrap_resamples=100,
        seed=42,
    )
    assert report["metadata"]["num_samples"] == 20
    assert report["metadata"]["num_clusters"] == 5
    assert set(report["per_category_metrics"]["degradation_level"].keys()) == {
        "L0",
        "L1",
        "L2",
        "L3",
    }
    assert report["failure_slices"]["json_parse_failed"]["count"] == 1
    assert report["failure_slices"]["schema_invalid"]["count"] == 1
    assert report["bootstrap_ci"]["kv_f1"]["ci_low"] <= report["metrics"]["kv_f1"]
    assert report["metrics"]["kv_f1"] <= report["bootstrap_ci"]["kv_f1"]["ci_high"]

    md = render_report_markdown(report)
    assert "# Evaluation Report: `dry_run_smoke20`" in md
    assert "## Metadata" in md
    assert "## Per-Category Metrics (Degradation Level)" in md
    assert "## Failure Slices" in md
