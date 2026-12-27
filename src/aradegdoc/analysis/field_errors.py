"""Per-field error and schema validation failure audit for prediction JSONL files."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from aradegdoc.eval.metrics import SCALAR_FIELDS as _EVAL_SCALAR_FIELDS
from aradegdoc.schema import BenchmarkSample, DocRecord

# Canonical DocRecord scalar fields (single source of truth with frozen eval).
SCALAR_FIELDS: tuple[str, ...] = tuple(_EVAL_SCALAR_FIELDS)


def audit_field_errors(samples_path: Path, predictions_path: Path) -> dict[str, Any]:
    """Compute per-field TP/FP-on-null/FN/exact-match and schema validation failure audit."""
    samples: dict[str, BenchmarkSample] = {}
    with samples_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if line.strip():
                s = BenchmarkSample.model_validate_json(line)
                sid = s.metadata.sample_id
                if sid in samples:
                    raise ValueError(f"{samples_path}:{line_no}: duplicate sample_id {sid!r}")
                samples[sid] = s

    preds: dict[str, str] = {}
    with predictions_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict) or "sample_id" not in row or "prediction" not in row:
                    raise ValueError(
                        f"{predictions_path}:{line_no}: expected JSON object with "
                        "'sample_id' and 'prediction' keys"
                    )
                sid = str(row["sample_id"])
                if sid in preds:
                    raise ValueError(f"{predictions_path}:{line_no}: duplicate sample_id {sid!r}")
                preds[sid] = row["prediction"]

    per_field: dict[str, dict[str, Any]] = {
        k: {
            "gt_present_count": 0,
            "tp": 0,
            "fp_on_null": 0,
            "fn": 0,
            "exact_match": 0,
            "unannotated_in_source": False,
        }
        for k in SCALAR_FIELDS
    }

    json_parse_failures = 0
    missing_predictions = 0
    pydantic_failures = 0
    validation_error_types: Counter[str] = Counter()

    for sid in sorted(samples.keys()):
        sample = samples[sid]
        parsed_dict: dict[str, Any] | None = None
        if sid not in preds:
            missing_predictions += 1
        else:
            raw_pred = preds[sid]
            try:
                obj = json.loads(raw_pred)
                if isinstance(obj, dict):
                    parsed_dict = obj
                else:
                    json_parse_failures += 1
            except (json.JSONDecodeError, TypeError, ValueError):
                json_parse_failures += 1

        if parsed_dict is not None:
            try:
                DocRecord.model_validate(parsed_dict)
            except ValidationError as exc:
                pydantic_failures += 1
                for err in exc.errors(include_input=False, include_context=False):
                    loc = ".".join(map(str, err["loc"])) or "<root>"
                    validation_error_types[f"{loc}:{err['type']}"] += 1

        gt_dict = sample.ground_truth.model_dump(mode="json")
        for field in SCALAR_FIELDS:
            gt_val = gt_dict.get(field)
            pred_val = parsed_dict.get(field) if parsed_dict is not None else None
            if gt_val is not None:
                per_field[field]["gt_present_count"] += 1
                if pred_val is not None:
                    per_field[field]["tp"] += 1
                    if str(pred_val).strip() == str(gt_val).strip():
                        per_field[field]["exact_match"] += 1
                else:
                    per_field[field]["fn"] += 1
            else:
                if pred_val is not None:
                    per_field[field]["fp_on_null"] += 1

    for field in SCALAR_FIELDS:
        if per_field[field]["gt_present_count"] == 0:
            per_field[field]["unannotated_in_source"] = True

    return {
        "num_samples": len(samples),
        "schema_validation_audit": {
            "missing_predictions": missing_predictions,
            "json_parse_failures": json_parse_failures,
            "pydantic_validation_failures": pydantic_failures,
            "error_breakdown": dict(sorted(validation_error_types.items())),
        },
        "per_field": per_field,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = audit_field_errors(args.samples, args.predictions)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
