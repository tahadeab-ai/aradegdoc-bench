"""Exercise the public evaluator with generated Arabic smoke fixtures."""

import json
import subprocess
import sys

import pytest

from aradegdoc.synth.smoke_20 import generate_smoke_20


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    path = tmp_path_factory.mktemp("eval-smoke")
    return path / "samples.jsonl", generate_smoke_20(path)


def _run(samples, predictions):
    return subprocess.run(
        [sys.executable, "-m", "aradegdoc.eval", str(samples), str(predictions)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_eval_cli_scores_raw_output_and_rejects_bad_coverage(smoke, tmp_path):
    manifest, samples = smoke
    predictions = tmp_path / "predictions.jsonl"
    rows = [
        {
            "sample_id": sample.metadata.sample_id,
            "prediction": sample.ground_truth.model_dump_json(),
        }
        for sample in reversed(samples)
    ]

    def run_rows(rows):
        predictions.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return _run(manifest, predictions)

    result = run_rows(rows)
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["num_samples"] == 20
    assert summary["metrics"]["kv_f1"] == 1.0
    assert summary["metrics"]["numeral_script_error_rate"] == 0.0
    assert "truncation_rate" not in summary["metrics"]

    rows[0]["prediction"] = "invalid JSON"
    rows[1]["prediction"] = '{"unknown_field":null}'
    rows[-1]["prediction"] = rows[-1]["prediction"].replace("١٢٥٠", "1250")
    result = run_rows(rows)
    assert result.returncode == 0, result.stderr
    metrics = json.loads(result.stdout)["metrics"]
    assert metrics["json_parse_rate"] == 19 / 20
    assert metrics["schema_valid_rate"] == 18 / 20
    assert metrics["numeral_script_error_rate"] > 0

    cases = [
        (rows[:-1], "1 missing, 0 unknown"),
        (rows + [{"sample_id": "unknown", "prediction": "{}"}], "0 missing, 1 unknown"),
        (rows + [rows[0]], "duplicate sample_id"),
        ([{"sample_id": rows[0]["sample_id"], "prediction": {}}], "prediction (string_type)"),
    ]
    for bad_rows, diagnostic in cases:
        result = run_rows(bad_rows)
        assert result.returncode == 2
        assert diagnostic in result.stderr
        assert result.stdout == ""


def test_eval_cli_rejects_invalid_manifest(smoke, tmp_path):
    manifest, _ = smoke
    bad_manifest = tmp_path / "bad.jsonl"
    row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    row["ground_truth"]["handwritten_note"] = "نص اصطناعي"
    bad_manifest.write_text("\n" + json.dumps(row), encoding="utf-8")
    predictions = tmp_path / "predictions.jsonl"
    predictions.touch()
    result = _run(bad_manifest, predictions)
    assert result.returncode == 2
    assert "bad.jsonl:2:" in result.stderr
    assert result.stdout == ""
