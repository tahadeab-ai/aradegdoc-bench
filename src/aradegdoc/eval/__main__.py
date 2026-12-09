"""Score saved prediction text against a local benchmark manifest."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aradegdoc.eval.metrics import aggregate_scores, score_sample
from aradegdoc.schema import BenchmarkSample


class PredictionRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    prediction: str


Row = TypeVar("Row", bound=BaseModel)


def _read_rows(
    path: Path, schema: type[Row], get_id: Callable[[Row], str]
) -> dict[str, Row]:
    rows: dict[str, Row] = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = schema.model_validate_json(line)
            except ValidationError as exc:
                # Locations and error codes suffice to fix the row.
                issues = ", ".join(
                    f"{'.'.join(map(str, error['loc'])) or '<row>'} ({error['type']})"
                    for error in exc.errors(include_input=False, include_context=False)
                )
                raise ValueError(f"{path}:{line_number}: {issues}") from None
            sample_id = get_id(row)
            if not sample_id.strip():
                raise ValueError(f"{path}:{line_number}: empty sample_id")
            if sample_id in rows:
                raise ValueError(f"{path}:{line_number}: duplicate sample_id {sample_id!r}")
            rows[sample_id] = row
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="BenchmarkSample JSONL manifest")
    parser.add_argument("predictions", type=Path, help="JSONL with sample_id and prediction strings")
    args = parser.parse_args()
    try:
        samples = _read_rows(args.samples, BenchmarkSample, lambda row: row.metadata.sample_id)
        predictions = _read_rows(
            args.predictions, PredictionRow, lambda row: row.sample_id
        )
        if not samples:
            raise ValueError("sample manifest is empty")
        missing = samples.keys() - predictions.keys()
        extra = predictions.keys() - samples.keys()
        if missing or extra:
            raise ValueError(
                f"prediction coverage mismatch ({len(missing)} missing, {len(extra)} unknown)"
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    scores = [score_sample(row, predictions[key].prediction) for key, row in samples.items()]
    metrics = aggregate_scores(scores)
    del metrics["truncation_rate"]  # This input format carries no token counts.
    print(json.dumps({"num_samples": len(samples), "metrics": metrics}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
