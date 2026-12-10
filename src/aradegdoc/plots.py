"""Reproducible 300-DPI publication figures generated strictly from artifacts/*_summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_LEVELS = ("L0", "L1", "L2", "L3")

_MODEL_SPECS: list[tuple[str, str, str, str]] = [
    ("baseline_tesseract_regex_summary.json", "Tesseract + Regex", "#7f8c8d", "s"),
    ("baseline_qwen35_2b_fp16_summary.json", "Qwen3.5-2B (Zero-Shot)", "#e67e22", "o"),
    ("baseline_qwen3vl_4b_4bit_summary.json", "Qwen3-VL-4B (4-bit)", "#9b59b6", "^"),
    ("baseline_nuextract3_fp16_summary.json", "NuExtract3 (FP16)", "#2980b9", "D"),
    ("aradegdoc_vlm_2b_lora_summary.json", "AraDegDoc-VLM-2B (LoRA)", "#16a085", "*"),
]


def _load_summaries(artifacts_dir: Path) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for path in sorted(artifacts_dir.glob("*_summary.json")):
        loaded[path.name] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def plot_degradation_curves(summaries: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Plot L0-L3 KV-F1 and Over-Extraction curves across models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    x = list(range(len(_LEVELS)))

    for filename, label, color, marker in _MODEL_SPECS:
        data = summaries.get(filename)
        if not data or not isinstance(data.get("per_level"), dict):
            continue
        per_lvl = data["per_level"]
        kv_vals = [float(per_lvl[lvl]["kv_f1"]) for lvl in _LEVELS if lvl in per_lvl]
        oe_vals = [
            float(per_lvl[lvl]["over_extraction_rate_overall"])
            for lvl in _LEVELS
            if lvl in per_lvl
        ]
        if len(kv_vals) != len(_LEVELS):
            continue

        lw = 2.6 if "AraDegDoc-VLM" in label else 1.8
        ms = 9 if "AraDegDoc-VLM" in label else 6
        axes[0].plot(x, kv_vals, label=label, color=color, marker=marker, linewidth=lw, markersize=ms)
        axes[1].plot(x, oe_vals, label=label, color=color, marker=marker, linewidth=lw, markersize=ms)

        # Annotate overall 95% cluster bootstrap CI band on AraDegDoc-VLM-2B
        ci_kv = data.get("bootstrap_ci", {}).get("kv_f1")
        if ci_kv and "AraDegDoc-VLM" in label:
            half_err = max(
                float(ci_kv["point_estimate"]) - float(ci_kv["ci_low"]),
                float(ci_kv["ci_high"]) - float(ci_kv["point_estimate"]),
            )
            axes[0].errorbar(
                x,
                kv_vals,
                yerr=half_err,
                fmt="none",
                ecolor=color,
                alpha=0.35,
                capsize=3,
            )

    axes[0].set_title("Extraction Accuracy (KV-F1) Across Degradation Levels")
    axes[0].set_xticks(x, _LEVELS)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_xlabel("Degradation Level")
    axes[0].set_ylabel("KV-F1 (higher is better)")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].set_title("Over-Extraction Rate Across Degradation Levels")
    axes[1].set_xticks(x, _LEVELS)
    axes[1].set_ylim(-0.02, 0.6)
    axes[1].set_xlabel("Degradation Level")
    axes[1].set_ylabel("Over-Extraction Rate (lower is better)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left", fontsize=8, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_abstention_tradeoff(summaries: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Plot Over-Extraction Rate vs False Abstention Rate across models."""
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=300)

    for filename, label, color, marker in _MODEL_SPECS:
        data = summaries.get(filename)
        if not data or not isinstance(data.get("metrics"), dict):
            continue
        m = data["metrics"]
        x_val = float(m.get("over_extraction_rate_overall", 0.0))
        y_val = float(m.get("false_abstention_rate", 0.0))
        size = 180 if "AraDegDoc-VLM" in label else 100
        ax.scatter(x_val, y_val, label=label, color=color, marker=marker, s=size, zorder=3)
        ax.annotate(
            label,
            (x_val, y_val),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8.5,
        )

    ax.scatter(0.0, 0.0, color="#2ecc71", marker="P", s=110, zorder=4, label="Ideal (0, 0)")
    ax.set_title("Abstention Calibration Trade-Off (test_paired)")
    ax.set_xlabel("Over-Extraction Rate Overall (lower is better)")
    ax.set_ylabel("False Abstention Rate (lower is better)")
    ax.set_xlim(-0.03, 0.42)
    ax.set_ylim(-0.03, 0.65)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_unsharp(summaries: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Plot Raw vs Unsharp-Mask preprocessing on L2 and L3 degraded documents."""
    ablation = summaries.get("aradegdoc_vlm_2b_unsharp_summary.json")
    lora = summaries.get("aradegdoc_vlm_2b_lora_summary.json")
    if not ablation:
        return

    raw_levels = ablation.get("raw_per_level") or (lora.get("per_level", {}) if lora else {})
    unsharp_levels = ablation.get("per_level", {})

    levels = [lvl for lvl in ("L2", "L3") if lvl in raw_levels and lvl in unsharp_levels]
    if not levels:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)
    x = list(range(len(levels)))
    width = 0.34

    for ax, metric_key, title, ylabel in (
        (axes[0], "kv_f1", "KV-F1: Raw vs Unsharp-Mask", "KV-F1 (higher is better)"),
        (
            axes[1],
            "over_extraction_rate_overall",
            "Over-Extraction: Raw vs Unsharp-Mask",
            "Over-Extraction Rate (lower is better)",
        ),
    ):
        raw_vals = [float(raw_levels[lvl][metric_key]) for lvl in levels]
        unsharp_vals = [float(unsharp_levels[lvl][metric_key]) for lvl in levels]

        b1 = ax.bar([i - width / 2 for i in x], raw_vals, width, label="Raw Input", color="#34495e")
        b2 = ax.bar(
            [i + width / 2 for i in x],
            unsharp_vals,
            width,
            label="Unsharp-Mask (r=2, p=150, t=3)",
            color="#16a085",
        )
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        ax.set_title(title)
        ax.set_xticks(x, levels)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, max(max(raw_vals + unsharp_vals) * 1.25, 0.15))
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(artifacts_dir: Path, figures_dir: Path) -> list[Path]:
    """Generate all 3 publication figures from artifacts/*_summary.json."""
    summaries = _load_summaries(artifacts_dir)
    generated: list[Path] = []

    p1 = figures_dir / "degradation_curves.png"
    plot_degradation_curves(summaries, p1)
    generated.append(p1)

    p2 = figures_dir / "abstention_tradeoff.png"
    plot_abstention_tradeoff(summaries, p2)
    generated.append(p2)

    p3 = figures_dir / "ablation_unsharp.png"
    if "aradegdoc_vlm_2b_unsharp_summary.json" in summaries:
        plot_ablation_unsharp(summaries, p3)
        generated.append(p3)

    return generated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 300-DPI AraDegDoc-Bench figures.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--figures-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args(argv)
    paths = generate_all_figures(args.artifacts_dir, args.figures_dir)
    for p in paths:
        print(f"Generated {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
