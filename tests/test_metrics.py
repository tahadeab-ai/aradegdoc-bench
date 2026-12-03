"""Unit and anti-gaming tests for the frozen evaluation engine."""

from __future__ import annotations

import json

from aradegdoc.eval.bootstrap import cluster_bootstrap_ci
from aradegdoc.eval.metrics import SCALAR_FIELDS, aggregate_scores, score_sample, values_match
from aradegdoc.eval.normalization import has_numeral_script_mismatch, normalize_arabic_text
from aradegdoc.schema import BenchmarkSample, DocRecord, SampleMetadata


def _make_sample(
    sample_id: str = "s1",
    base_doc_id: str = "doc1",
    degradation_level: str = "L1",
    field_states: dict[str, str] | None = None,
    readable_at_l0: dict[str, bool] | None = None,
    **gt_kwargs: object,
) -> BenchmarkSample:
    gt = DocRecord(**gt_kwargs)  # type: ignore[arg-type]
    if field_states is None:
        field_states = {
            f: ("present" if getattr(gt, f) is not None else "absent") for f in SCALAR_FIELDS
        }
    if readable_at_l0 is None:
        readable_at_l0 = {f: (state == "present") for f, state in field_states.items()}
    meta = SampleMetadata(
        sample_id=sample_id,
        base_doc_id=base_doc_id,
        degradation_level=degradation_level,  # type: ignore[arg-type]
        template_id="tmpl_01",
        font_id="amiri",
        writer_id=None,
        source_split="synthetic_paired",
        seed=42,
        field_states=field_states,  # type: ignore[arg-type]
        readable_at_L0=readable_at_l0,
        consent_redacted=True,
    )
    return BenchmarkSample(metadata=meta, ground_truth=gt)


def test_five_scoring_cases_and_omitted_key_equivalence() -> None:
    # 11 scalar fields total:
    # - Case 4 (TP): doc_type="invoice", total_numeric=100.0
    # - Case 5 (FP+FN mismatch): currency="SAR" vs "AED"
    # - Case 3 (FN false abstention): date_iso="2026-01-15" vs null
    # - Case 2 (FP hallucination): tax_numeric=None vs 15.0
    # - Case 1 (TN): remaining 6 fields are None in both GT and pred
    sample = _make_sample(
        doc_type="invoice",
        total_numeric=100.0,
        currency="SAR",
        date_iso="2026-01-15",
    )
    explicit_null_pred = {
        "doc_type": "invoice",
        "vendor_or_org": None,
        "document_id": None,
        "date_raw": None,
        "date_iso": None,
        "currency": "AED",
        "total_raw": None,
        "total_numeric": 100.0,
        "tax_numeric": 15.0,
        "has_handwriting": None,
        "handwritten_note": None,
    }
    omitted_null_pred = {
        "doc_type": "invoice",
        "currency": "AED",
        "total_numeric": 100.0,
        "tax_numeric": 15.0,
    }

    res_explicit = score_sample(sample, json.dumps(explicit_null_pred))
    res_omitted = score_sample(sample, json.dumps(omitted_null_pred))

    for res in (res_explicit, res_omitted):
        assert res["json_parse_ok"] is True
        assert res["schema_valid_ok"] is True
        assert res["tp"] == 2
        assert res["fp"] == 2  # currency mismatch + tax_numeric hallucination
        assert res["fn"] == 2  # currency mismatch + date_iso abstention
        assert res["tn"] == 6


def test_all_null_gaming_fails() -> None:
    # 6 present fields, 3 absent, 2 illegible (total 11 scalar fields)
    field_states = {
        "doc_type": "present",
        "vendor_or_org": "present",
        "document_id": "present",
        "date_raw": "present",
        "currency": "present",
        "total_numeric": "present",
        "date_iso": "absent",
        "total_raw": "absent",
        "tax_numeric": "absent",
        "has_handwriting": "illegible",
        "handwritten_note": "illegible",
    }
    sample = _make_sample(
        field_states=field_states,
        doc_type="receipt",
        vendor_or_org="شركة النور",
        document_id="INV-101",
        date_raw="٢٠٢٦/٠١/٠٥",
        currency="SAR",
        total_numeric=250.0,
    )
    res = score_sample(sample, "{}")
    agg = aggregate_scores([res])

    assert agg["kv_f1"] == 0.0
    assert agg["recall"] == 0.0
    assert agg["false_abstention_rate"] == 1.0
    assert agg["over_extraction_rate_overall"] == 0.0


def test_all_hallucinating_on_absent_and_illegible() -> None:
    field_states = {
        "doc_type": "present",
        "vendor_or_org": "absent",
        "document_id": "absent",
        "date_raw": "absent",
        "date_iso": "absent",
        "currency": "absent",
        "total_raw": "illegible",
        "total_numeric": "illegible",
        "tax_numeric": "illegible",
        "has_handwriting": "illegible",
        "handwritten_note": "illegible",
    }
    sample = _make_sample(field_states=field_states, doc_type="invoice")
    junk_pred = json.dumps(
        {
            "doc_type": "invoice",
            "vendor_or_org": "junk",
            "document_id": "999",
            "date_raw": "2026-01-01",
            "date_iso": "2026-01-01",
            "currency": "USD",
            "total_raw": "999",
            "total_numeric": 999.0,
            "tax_numeric": 99.0,
            "has_handwriting": True,
            "handwritten_note": "junk note",
        }
    )
    res = score_sample(sample, junk_pred)
    agg = aggregate_scores([res])

    assert agg["over_extraction_rate_absent"] == 1.0
    assert agg["over_extraction_rate_illegible"] == 1.0


def test_dual_numeral_script_mismatch() -> None:
    assert values_match("total_raw", "١٢٥٠", "1250") is False
    assert has_numeral_script_mismatch("١٢٥٠", "1250") is True

    sample = _make_sample(total_raw="١٢٥٠")
    res = score_sample(sample, json.dumps({"total_raw": "1250"}))
    agg = aggregate_scores([res])

    assert res["tp"] == 0
    assert agg["numeral_script_error_rate"] == 1.0


def test_arabic_normalization_preserves_arabic_indic_digits() -> None:
    raw = "  شَرِكَـةُ   الأَمَلِ  لِلتِّجَارَةِ   ١٢٣٤  أ إ آ ة ى  "
    norm = normalize_arabic_text(raw)
    assert norm == "شركه الامل للتجاره ١٢٣٤ ا ا ا ه ي"
    assert "١٢٣٤" in norm
    assert "1234" not in norm


def test_cluster_bootstrap_ci_reproducible_and_bounded() -> None:
    rows = []
    for doc_idx in range(10):
        base_doc_id = f"doc_{doc_idx:02d}"
        for level_idx, level in enumerate(("L0", "L1", "L2", "L3")):
            sample = _make_sample(
                sample_id=f"{base_doc_id}_{level}",
                base_doc_id=base_doc_id,
                degradation_level=level,
                doc_type="invoice",
                total_numeric=100.0 + doc_idx,
            )
            # Vary accuracy across clusters so bootstrap CI has non-zero spread
            pred_total = 100.0 + doc_idx if (doc_idx + level_idx) % 2 == 0 else 0.0
            pred_json = json.dumps({"doc_type": "invoice", "total_numeric": pred_total})
            rows.append(score_sample(sample, pred_json))

    ci1 = cluster_bootstrap_ci(rows, metric_key="kv_f1", n_resamples=500, seed=42)
    ci2 = cluster_bootstrap_ci(rows, metric_key="kv_f1", n_resamples=500, seed=42)

    assert ci1["n_clusters"] == 10
    assert ci1["n_samples"] == 40
    assert ci1["ci_low"] <= ci1["point_estimate"] <= ci1["ci_high"]
    assert ci1 == ci2
