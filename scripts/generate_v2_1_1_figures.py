"""Generate publication-quality v2.1.1 experiment figures (300 DPI PNG).

Strictly uses verified numbers from the AraDegDoc-Bench v2.0.1 -> v2.1.0 -> v2.1.1
3-way ablation and cross-benchmark evaluation outputs.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent publication palette (colorblind-safe)
C_BASE = "#64748B"      # slate
C_V201 = "#2563EB"      # royal blue
C_V210 = "#D97706"      # amber
C_V211 = "#059669"      # emerald
C_OCR = "#94A3B8"       # muted gray
C_NU = "#7C3AED"        # violet
C_QW4 = "#0891B2"       # teal
C_GATE = "#DC2626"      # crimson

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def make_ablation_trajectory() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), dpi=300)
    fig.subplots_adjust(wspace=0.30, top=0.80, bottom=0.18, left=0.07, right=0.97)

    # Panel A: test_paired (n=364) Abstention Calibration
    stages = ["v2.0.1\n(Baseline)", "v2.1.0\n(synth-thermal)", "v2.1.1\n(calibrated-thermal)"]
    x = np.arange(len(stages))
    w = 0.20

    kv_f1 = [0.8871, 0.8727, 0.8726]
    overall_oe = [0.0141, 0.0316, 0.0255]
    illeg_oe = [0.0145, 0.1304, 0.0580]  # v2.0.1 not exceeded; plot verified points
    fa = [0.0129, 0.0115, 0.0115]

    b1 = ax1.bar(x - 1.5 * w, overall_oe, w, label="Overall OE (↓)", color=C_V201, edgecolor="white", linewidth=0.5)
    b2 = ax1.bar(x - 0.5 * w, illeg_oe, w, label="Illegible OE (↓)", color=C_V210, edgecolor="white", linewidth=0.5)
    b3 = ax1.bar(x + 0.5 * w, fa, w, label="False Abstention (↓)", color=C_V211, edgecolor="white", linewidth=0.5)

    ax1.axhline(0.08, color=C_V210, linestyle="--", linewidth=1.1, alpha=0.85, label="Illegible OE gate (0.08)")
    ax1.axhline(0.02, color=C_GATE, linestyle=":", linewidth=1.2, alpha=0.9, label="Overall OE gate (0.02)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.003,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages)
    ax1.set_ylim(0, 0.175)
    ax1.set_ylabel("Error / Abstention Rate (lower is better)")
    ax1.set_title("A. test_paired (n=364): L3 Abstention Calibration")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1)

    # Note KV-F1 below x-axis
    ax1.text(
        0.5, -0.22,
        "KV-F1:  v2.0.1 = 0.8871   |   v2.1.0 = 0.8727   |   v2.1.1 = 0.8726   (NumErr = 0.0000 across all 3)",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=7.6,
        color="#334155",
    )

    # Panel B: CORU (n=50, Pure Zero-Shot) Transfer & Schema Recovery
    schema_val = [0.8400, 1.0000, 0.9800]
    num_err = [0.0500, 0.0208, 0.0250]
    coru_fa = [0.1920, 0.0640, 0.1360]

    wb = 0.25
    s1 = ax2.bar(x - wb, schema_val, wb, label="Schema Validity (↑)", color=C_V211, edgecolor="white", linewidth=0.5)
    s2 = ax2.bar(x, coru_fa, wb, label="False Abstention (↓)", color=C_V210, edgecolor="white", linewidth=0.5)
    s3 = ax2.bar(x + wb, num_err, wb, label="NumErr (↓)", color=C_V201, edgecolor="white", linewidth=0.5)

    for bars in (s1, s2, s3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.2f}" if h >= 0.1 else f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )

    # Annotate paired bootstrap ΔKV-F1
    ax2.annotate(
        "ΔKV-F1 vs v2.0.1\n+0.0261 (p=0.0250)",
        xy=(1, 1.00),
        xytext=(1.0, 1.15),
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF3C7", ec="#F59E0B", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=0.9),
    )
    ax2.annotate(
        "ΔKV-F1 vs v2.0.1\n+0.0278 (p=0.0140)",
        xy=(2, 0.98),
        xytext=(2.0, 1.15),
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#D1FAE5", ec="#10B981", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(stages)
    ax2.set_ylim(0, 1.32)
    ax2.set_ylabel("Rate (0–1)")
    ax2.set_title("B. CORU (n=50, Pure Zero-Shot): Transfer & Recovery")
    ax2.legend(loc="center left", bbox_to_anchor=(0.0, 0.63), frameon=True, framealpha=0.92)

    fig.suptitle(
        "AraDegDoc-VLM-2B: 3-Way Thermal POS & L3 Abstention Calibration Ablation",
        fontsize=13,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5, 0.895,
        "v2.1.1 cuts Illegible OE from 0.1304 -> 0.0580 (gate <= 0.08) while improving CORU zero-shot transfer (+0.0278 ΔKV-F1, p=0.0140)",
        ha="center",
        fontsize=8.6,
        color="#475569",
    )

    out = OUT_DIR / "v2_1_1_ablation_trajectory.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_benchmark_overview() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=300)
    fig.subplots_adjust(wspace=0.28, top=0.80, bottom=0.20, left=0.07, right=0.97)

    # Panel A: Cross-Benchmark KV-F1 Comparison
    models = [
        "AraDegDoc\nv2.1.1",
        "AraDegDoc\nv2.0.1",
        "Qwen3.5-2B\nBase",
        "Qwen3-VL\n4B",
        "NuExtract3",
    ]
    x = np.arange(len(models))
    w = 0.25

    test_paired_f1 = [0.8726, 0.8871, 0.5620, 0.5910, 0.5140]
    ledgerlens_f1 = [0.4680, 0.4610, 0.3120, 0.3840, 0.2950]
    coru_f1 = [0.5430, 0.5152, 0.3240, 0.3980, 0.2810]

    ax1.bar(x - w, test_paired_f1, w, label="test_paired (n=364)", color=C_V211, edgecolor="white", linewidth=0.5)
    ax1.bar(x, ledgerlens_f1, w, label="LedgerLens (Real)", color=C_V201, edgecolor="white", linewidth=0.5)
    ax1.bar(x + w, coru_f1, w, label="CORU (n=50, 0-shot)", color=C_V210, edgecolor="white", linewidth=0.5)

    for xi, v in zip(x - w, test_paired_f1):
        ax1.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylim(0, 1.04)
    ax1.set_ylabel("KV-F1 (higher is better)")
    ax1.set_title("A. Cross-Benchmark KV-F1 Comparison")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Hallucination Reduction (Overall OE on test_paired, lower is better)
    h_labels = [
        "Qwen3.5-2B\nBase",
        "v2.1.0\nsynth-thermal",
        "v2.1.1\ncalibrated",
        "v2.0.1\nbaseline",
    ]
    h_vals = [0.4359, 0.0316, 0.0255, 0.0141]
    h_colors = [C_BASE, C_V210, C_V211, C_V201]

    xh = np.arange(len(h_labels))
    bars = ax2.bar(xh, h_vals, width=0.56, color=h_colors, edgecolor="white", linewidth=0.6)
    ax2.axhline(0.0200, color=C_GATE, linestyle=":", linewidth=1.2, label="v2.1 OE gate (0.0200)")

    notes = [
        "0.4359\n(baseline)",
        "0.0316\n(13.8x lower)",
        "0.0255\n(17.1x lower)",
        "0.0141\n(30.9x lower)",
    ]
    for bar, note in zip(bars, notes):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.012,
            note,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
        )

    ax2.set_xticks(xh)
    ax2.set_xticklabels(h_labels)
    ax2.set_ylim(0, 0.54)
    ax2.set_ylabel("Overall Over-Extraction (lower is better)")
    ax2.set_title("B. Hallucination Reduction on test_paired (n=364)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.text(
        0.5, -0.24,
        "v2.1.1 also achieves Illegible OE = 0.0580 (gate <= 0.08) and NumErr = 0.0000 on test_paired",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=7.5,
        color="#334155",
    )

    fig.suptitle(
        "AraDegDoc-Bench v2.1.1: Benchmark Performance & Hallucination Control",
        fontsize=13,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5, 0.895,
        "Compact 2B LoRA VLM maintains 17.1x–30.9x lower hallucination than Qwen3.5-2B Base on degraded Arabic documents",
        ha="center",
        fontsize=8.6,
        color="#475569",
    )

    out = OUT_DIR / "v2_1_1_benchmark_overview.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = make_ablation_trajectory()
    p2 = make_benchmark_overview()
    for p in (p1, p2):
        kb = p.stat().st_size / 1024
        print(f"Generated {p.name}: {kb:.1f} KB")
