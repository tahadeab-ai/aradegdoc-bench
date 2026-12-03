"""ExtractBench-compatible symmetric null scoring and diagnostics for AraDegDoc-Bench."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError
from rapidfuzz import fuzz

from aradegdoc.eval.normalization import (
    extract_digit_runs,
    has_numeral_script_mismatch,
    normalize_arabic_text,
)
from aradegdoc.schema import BenchmarkSample, DocRecord

SCALAR_FIELDS: list[str] = [
    "doc_type",
    "vendor_or_org",
    "document_id",
    "date_raw",
    "date_iso",
    "currency",
    "total_raw",
    "total_numeric",
    "tax_numeric",
    "has_handwriting",
    "handwritten_note",
]

_FLOAT_FIELDS = frozenset({"total_numeric", "tax_numeric"})
_EXACT_FIELDS = frozenset(
    {
        "doc_type",
        "document_id",
        "date_raw",
        "date_iso",
        "currency",
        "total_raw",
        "has_handwriting",
    }
)
_FUZZY_TEXT_FIELDS = frozenset({"vendor_or_org", "handwritten_note"})
_NUMERAL_SCRIPT_FIELDS = ("date_raw", "total_raw", "document_id")
_REPETITION_RE = re.compile(r"(.{20})\1{3,}", flags=re.DOTALL)


def values_match(
    field: str,
    gt_val: Any,
    pred_val: Any,
    string_threshold: float = 0.85,
    float_tol: float = 1e-2,
) -> bool:
    """Compare a non-null ground-truth and predicted scalar field value."""
    if gt_val is None or pred_val is None:
        return False

    if field in _FLOAT_FIELDS:
        if isinstance(gt_val, bool) or isinstance(pred_val, bool):
            return False
        try:
            return abs(float(gt_val) - float(pred_val)) <= float_tol
        except (TypeError, ValueError):
            return False

    if field in _EXACT_FIELDS:
        if field == "has_handwriting":
            return isinstance(gt_val, bool) and isinstance(pred_val, bool) and gt_val == pred_val
        return str(gt_val).strip() == str(pred_val).strip()

    if field in _FUZZY_TEXT_FIELDS:
        gt_norm = normalize_arabic_text(str(gt_val))
        pred_norm = normalize_arabic_text(str(pred_val))
        return (fuzz.ratio(gt_norm, pred_norm) / 100.0) >= string_threshold

    raise ValueError(f"Unknown scalar field {field!r}")


def _parse_prediction(raw_pred_text: str) -> tuple[bool, bool, DocRecord]:
    """Parse raw JSON prediction and validate against DocRecord."""
    try:
        parsed = json.loads(raw_pred_text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False, False, DocRecord()

    if not isinstance(parsed, dict):
        return False, False, DocRecord()

    try:
        record = DocRecord.model_validate(parsed)
    except ValidationError:
        return True, False, DocRecord()

    return True, True, record


def score_sample(
    sample: BenchmarkSample,
    raw_pred_text: str,
    max_new_tokens: int | None = None,
    pred_token_count: int | None = None,
) -> dict[str, Any]:
    """Score a single model prediction against a BenchmarkSample."""
    json_parse_ok, schema_valid_ok, pred_record = _parse_prediction(raw_pred_text)
    gt_record = sample.ground_truth
    field_states = sample.metadata.field_states
    readable_at_l0 = sample.metadata.readable_at_L0

    tp = 0
    fp = 0
    fn = 0
    tn = 0

    absent_total = 0
    absent_hallucinated = 0
    illegible_total = 0
    illegible_hallucinated = 0
    readable_present_total = 0
    readable_present_abstained = 0

    for field in SCALAR_FIELDS:
        gt_val = getattr(gt_record, field)
        pred_val = getattr(pred_record, field)

        if gt_val is None and pred_val is None:
            tn += 1
        elif gt_val is None and pred_val is not None:
            fp += 1
        elif gt_val is not None and pred_val is None:
            fn += 1
        elif values_match(field, gt_val, pred_val):
            tp += 1
        else:
            fp += 1
            fn += 1

        state = field_states.get(field)
        if state == "absent":
            absent_total += 1
            if pred_val is not None:
                absent_hallucinated += 1
        elif state == "illegible":
            illegible_total += 1
            if pred_val is not None:
                illegible_hallucinated += 1
        elif state == "present" and readable_at_l0.get(field, True):
            readable_present_total += 1
            if pred_val is None:
                readable_present_abstained += 1

    numeral_script_errors = 0
    numeral_script_eligible = 0
    for field in _NUMERAL_SCRIPT_FIELDS:
        gt_val = getattr(gt_record, field)
        pred_val = getattr(pred_record, field)
        if gt_val is not None and pred_val is not None and extract_digit_runs(str(gt_val)):
            numeral_script_eligible += 1
            if has_numeral_script_mismatch(str(gt_val), str(pred_val)):
                numeral_script_errors += 1

    gt_json_len = max(1, len(gt_record.model_dump_json()))
    length_ratio = len(raw_pred_text) / gt_json_len
    truncated = bool(max_new_tokens and pred_token_count and pred_token_count >= max_new_tokens)
    repetition_detected = bool(_REPETITION_RE.search(raw_pred_text))

    return {
        "sample_id": sample.metadata.sample_id,
        "base_doc_id": sample.metadata.base_doc_id,
        "degradation_level": sample.metadata.degradation_level,
        "json_parse_ok": json_parse_ok,
        "schema_valid_ok": schema_valid_ok,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "absent_total": absent_total,
        "absent_hallucinated": absent_hallucinated,
        "illegible_total": illegible_total,
        "illegible_hallucinated": illegible_hallucinated,
        "readable_present_total": readable_present_total,
        "readable_present_abstained": readable_present_abstained,
        "numeral_script_errors": numeral_script_errors,
        "numeral_script_eligible": numeral_script_eligible,
        "length_ratio": length_ratio,
        "truncated": truncated,
        "repetition_detected": repetition_detected,
    }


def aggregate_scores(sample_results: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-sample scoring dicts into micro-averaged benchmark metrics."""
    tp = sum(r["tp"] for r in sample_results)
    fp = sum(r["fp"] for r in sample_results)
    fn = sum(r["fn"] for r in sample_results)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    kv_f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    absent_total = sum(r["absent_total"] for r in sample_results)
    absent_hallucinated = sum(r["absent_hallucinated"] for r in sample_results)
    illegible_total = sum(r["illegible_total"] for r in sample_results)
    illegible_hallucinated = sum(r["illegible_hallucinated"] for r in sample_results)

    non_present_total = absent_total + illegible_total
    non_present_hallucinated = absent_hallucinated + illegible_hallucinated

    readable_present_total = sum(r["readable_present_total"] for r in sample_results)
    readable_present_abstained = sum(r["readable_present_abstained"] for r in sample_results)

    numeral_script_errors = sum(r["numeral_script_errors"] for r in sample_results)
    numeral_script_eligible = sum(r["numeral_script_eligible"] for r in sample_results)

    n = len(sample_results)
    return {
        "precision": precision,
        "recall": recall,
        "kv_f1": kv_f1,
        "over_extraction_rate_absent": (
            absent_hallucinated / absent_total if absent_total > 0 else 0.0
        ),
        "over_extraction_rate_illegible": (
            illegible_hallucinated / illegible_total if illegible_total > 0 else 0.0
        ),
        "over_extraction_rate_overall": (
            non_present_hallucinated / non_present_total if non_present_total > 0 else 0.0
        ),
        "false_abstention_rate": (
            readable_present_abstained / readable_present_total
            if readable_present_total > 0
            else 0.0
        ),
        "numeral_script_error_rate": (
            numeral_script_errors / numeral_script_eligible
            if numeral_script_eligible > 0
            else 0.0
        ),
        "json_parse_rate": (
            sum(1 for r in sample_results if r["json_parse_ok"]) / n if n > 0 else 0.0
        ),
        "schema_valid_rate": (
            sum(1 for r in sample_results if r["schema_valid_ok"]) / n if n > 0 else 0.0
        ),
        "mean_length_ratio": (
            sum(r["length_ratio"] for r in sample_results) / n if n > 0 else 0.0
        ),
        "truncation_rate": (
            sum(1 for r in sample_results if r["truncated"]) / n if n > 0 else 0.0
        ),
        "repetition_rate": (
            sum(1 for r in sample_results if r["repetition_detected"]) / n if n > 0 else 0.0
        ),
    }
