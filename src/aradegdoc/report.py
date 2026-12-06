"""Generate and verify the benchmark summary table inside README.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

START_MARKER = "<!-- BENCHMARK_TABLE_START -->"
END_MARKER = "<!-- BENCHMARK_TABLE_END -->"


def _format_float(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.4f}"
    return "-"


def render_benchmark_table(artifacts_dir: Path) -> str:
    """Render a Markdown benchmark table from artifacts/*_summary.json files."""
    summary_files = sorted(artifacts_dir.glob("*_summary.json"))
    if not summary_files:
        return "No benchmark runs recorded yet (Phase 0)."

    lines = [
        "| Run | Split | KV-F1 | Over-Ext (Overall) | False Abstention | Numeral Script Err |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for path in summary_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else data
        run_name = str(
            data.get("model")
            or data.get("model_id")
            or data.get("run_name")
            or path.stem.removesuffix("_summary")
        )
        split = str(data.get("split") or ("smoke_20" if "smoke" in path.stem else "-"))
        kv_f1 = _format_float(metrics.get("kv_f1"))
        over_ext = _format_float(metrics.get("over_extraction_rate_overall"))
        false_abs = _format_float(metrics.get("false_abstention_rate"))
        num_err = _format_float(metrics.get("numeral_script_error_rate"))
        lines.append(f"| {run_name} | {split} | {kv_f1} | {over_ext} | {false_abs} | {num_err} |")
    return "\n".join(lines)


def update_readme_content(readme_text: str, table_markdown: str) -> str:
    """Replace the bounded benchmark block in README.md with table_markdown."""
    start_idx = readme_text.find(START_MARKER)
    end_idx = readme_text.find(END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(
            f"README.md must contain {START_MARKER} followed by {END_MARKER}."
        )

    before = readme_text[: start_idx + len(START_MARKER)]
    after = readme_text[end_idx:]
    return f"{before}\n{table_markdown}\n{after}"


def run_report(readme_path: Path, artifacts_dir: Path, check: bool = False) -> int:
    """Update README.md or verify it matches regenerated benchmark output."""
    current_text = readme_path.read_text(encoding="utf-8")
    table_md = render_benchmark_table(artifacts_dir)
    expected_text = update_readme_content(current_text, table_md)

    if check:
        if current_text != expected_text:
            print(
                "README.md benchmark table is out of date. Run `python -m aradegdoc.report`.",
                file=sys.stderr,
            )
            return 1
        print("README.md benchmark table is up to date.")
        return 0

    if current_text != expected_text:
        readme_path.write_text(expected_text, encoding="utf-8")
    print("Updated README.md benchmark table.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for benchmark report generation and verification."""
    parser = argparse.ArgumentParser(description="Generate or verify README benchmark table.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit with code 1 if README.md does not match regenerated output.",
    )
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)
    return run_report(readme_path=args.readme, artifacts_dir=args.artifacts_dir, check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
