"""Standardized JSON and Markdown evaluation report generator (outside frozen eval)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from aradegdoc.eval.bootstrap import cluster_bootstrap_ci
from aradegdoc.eval.metrics import aggregate_scores, score_sample
from aradegdoc.schema import BenchmarkSample


def _load_samples_jsonl(path: Path) -> list[BenchmarkSample]:
    samples: list[BenchmarkSample] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            sample = BenchmarkSample.model_validate_json(line)
            sid = sample.metadata.sample_id
            if sid in seen_ids:
                raise ValueError(f"{path}:{line_no}: duplicate sample_id {sid!r}")
            seen_ids.add(sid)
            samples.append(sample)
    if not samples:
        raise ValueError(f"{path}: sample manifest is empty")
    return sorted(samples, key=lambda s: s.metadata.sample_id)


def _load_predictions_jsonl(path: Path) -> dict[str, str]:
    preds: dict[str, str] = {}
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or "sample_id" not in row or "prediction" not in row:
                raise ValueError(
                    f"{path}:{line_no}: expected JSON object with 'sample_id' and 'prediction'"
                )
            sid = str(row["sample_id"])
            if not sid.strip():
                raise ValueError(f"{path}:{line_no}: empty sample_id")
            if sid in preds:
                raise ValueError(f"{path}:{line_no}: duplicate sample_id {sid!r}")
            preds[sid] = str(row["prediction"]) if row["prediction"] is not None else ""
    return preds


def build_evaluation_report(
    samples: list[BenchmarkSample],
    predictions: dict[str, str],
    *,
    run_name: str = "unnamed_run",
    model_id: str | None = None,
    split: str = "unspecified",
    bootstrap_resamples: int = 200,
    seed: int = 42,
    max_slice_ids: int = 25,
) -> dict[str, Any]:
    """Build a structured evaluation report separating metadata, metrics, and failure slices."""
    if not samples:
        raise ValueError("samples must not be empty")

    ordered_samples = sorted(samples, key=lambda s: s.metadata.sample_id)
    sample_scores: list[dict[str, Any]] = []
    by_level: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_source_split: dict[str, list[dict[str, Any]]] = defaultdict(list)

    slices: dict[str, list[str]] = {
        "missing_predictions": [],
        "json_parse_failed": [],
        "schema_invalid": [],
        "numeral_script_mismatch": [],
        "hallucinated_absent": [],
        "hallucinated_illegible": [],
        "false_abstention": [],
        "repetition_detected": [],
    }

    for sample in ordered_samples:
        sid = sample.metadata.sample_id
        if sid not in predictions:
            slices["missing_predictions"].append(sid)
            raw_pred = ""
        else:
            raw_pred = predictions[sid]

        scored = score_sample(sample, raw_pred)
        sample_scores.append(scored)
        by_level[sample.metadata.degradation_level].append(scored)
        by_source_split[sample.metadata.source_split].append(scored)

        if not scored["json_parse_ok"]:
            slices["json_parse_failed"].append(sid)
        elif not scored["schema_valid_ok"]:
            slices["schema_invalid"].append(sid)
        if scored["numeral_script_errors"] > 0:
            slices["numeral_script_mismatch"].append(sid)
        if scored["absent_hallucinated"] > 0:
            slices["hallucinated_absent"].append(sid)
        if scored["illegible_hallucinated"] > 0:
            slices["hallucinated_illegible"].append(sid)
        if scored["readable_present_abstained"] > 0:
            slices["false_abstention"].append(sid)
        if scored["repetition_detected"]:
            slices["repetition_detected"].append(sid)

    overall_metrics = aggregate_scores(sample_scores)
    overall_metrics.pop("truncation_rate", None)

    per_level_metrics = {
        level: {
            "num_samples": len(rows),
            "metrics": {
                k: v for k, v in aggregate_scores(rows).items() if k != "truncation_rate"
            },
        }
        for level, rows in sorted(by_level.items())
    }
    per_source_metrics = {
        src: {
            "num_samples": len(rows),
            "metrics": {
                k: v for k, v in aggregate_scores(rows).items() if k != "truncation_rate"
            },
        }
        for src, rows in sorted(by_source_split.items())
    }

    bootstrap_ci: dict[str, dict[str, float | int]] = {}
    if bootstrap_resamples > 0:
        for metric_key in ("kv_f1", "over_extraction_rate_overall", "false_abstention_rate"):
            bootstrap_ci[metric_key] = cluster_bootstrap_ci(
                sample_scores,
                metric_key=metric_key,
                n_resamples=bootstrap_resamples,
                seed=seed,
            )

    n_clusters = len({s.metadata.base_doc_id for s in ordered_samples})
    failure_slices = {
        name: {"count": len(ids), "sample_ids": ids[:max_slice_ids]}
        for name, ids in sorted(slices.items())
    }

    return {
        "metadata": {
            "report_schema_version": "1.0.0",
            "eval_engine": "v0.1.0-eval-freeze",
            "run_name": run_name,
            "model_id": model_id,
            "split": split,
            "num_samples": len(ordered_samples),
            "num_clusters": n_clusters,
            "seed": seed,
            "bootstrap_resamples": bootstrap_resamples,
        },
        "metrics": overall_metrics,
        "bootstrap_ci": bootstrap_ci,
        "per_category_metrics": {
            "degradation_level": per_level_metrics,
            "source_split": per_source_metrics,
        },
        "failure_slices": failure_slices,
    }


def render_report_markdown(report: dict[str, Any]) -> str:
    """Render a structured evaluation report dict as a concise Markdown summary."""
    meta = report["metadata"]
    m = report["metrics"]
    lines = [
        f"# Evaluation Report: `{meta['run_name']}`",
        "",
        "## Metadata",
        "",
        "| Key | Value |",
        "| --- | --- |",
        f"| Model ID | `{meta.get('model_id') or '-'}` |",
        f"| Split | `{meta['split']}` |",
        f"| Eval Engine | `{meta['eval_engine']}` |",
        f"| Samples / Clusters | {meta['num_samples']} / {meta['num_clusters']} |",
        f"| Seed / Resamples | {meta['seed']} / {meta['bootstrap_resamples']} |",
        "",
        "## Overall Metrics",
        "",
        "| Metric | Value | 95% Cluster Bootstrap CI |",
        "| --- | :---: | :---: |",
    ]

    ci_map = report.get("bootstrap_ci", {})
    for key in (
        "kv_f1",
        "precision",
        "recall",
        "over_extraction_rate_overall",
        "over_extraction_rate_absent",
        "over_extraction_rate_illegible",
        "false_abstention_rate",
        "numeral_script_error_rate",
        "json_parse_rate",
        "schema_valid_rate",
        "repetition_rate",
    ):
        val = float(m.get(key, 0.0))
        ci = ci_map.get(key)
        ci_str = f"[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]" if ci else "-"
        lines.append(f"| `{key}` | {val:.4f} | {ci_str} |")

    lines.extend(
        [
            "",
            "## Per-Category Metrics (Degradation Level)",
            "",
            "| Level | N | KV-F1 | Over-Ext | False Abst | NumErr | Schema Valid |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for level, payload in report["per_category_metrics"]["degradation_level"].items():
        lm = payload["metrics"]
        lines.append(
            f"| `{level}` | {payload['num_samples']} | {lm['kv_f1']:.4f} | "
            f"{lm['over_extraction_rate_overall']:.4f} | {lm['false_abstention_rate']:.4f} | "
            f"{lm['numeral_script_error_rate']:.4f} | {lm['schema_valid_rate']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Failure Slices",
            "",
            "| Slice | Count | Example Sample IDs |",
            "| --- | :---: | --- |",
        ]
    )
    for name, payload in report["failure_slices"].items():
        examples = ", ".join(f"`{sid}`" for sid in payload["sample_ids"][:5]) or "-"
        lines.append(f"| `{name}` | {payload['count']} | {examples} |")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating standardized JSON and Markdown evaluation reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="BenchmarkSample JSONL manifest")
    parser.add_argument("predictions", type=Path, help="Predictions JSONL file")
    parser.add_argument("--run-name", default="eval_run")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--split", default="unspecified")
    parser.add_argument("--bootstrap-resamples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args(argv)

    samples = _load_samples_jsonl(args.samples)
    predictions = _load_predictions_jsonl(args.predictions)
    report = build_evaluation_report(
        samples,
        predictions,
        run_name=args.run_name,
        model_id=args.model_id,
        split=args.split,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )

    json_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    md_text = render_report_markdown(report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json_text, encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    if args.out_json is None and args.out_md is None:
        print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
