"""Tests for AraDegDoc-Bench v2.1.0-preflight thermal POS simulator and analysis tools."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from aradegdoc.analysis.paired_bootstrap import paired_cluster_bootstrap
from aradegdoc.schema import DocRecord
from aradegdoc.synth.fonts import discover_arabic_fonts
from aradegdoc.synth.thermal.binarize import binarize_path2_coverage
from aradegdoc.synth.thermal.pipeline import generate_thermal_receipt


def test_font_registry_records_sha256() -> None:
    fonts = discover_arabic_fonts()
    for f in fonts:
        assert len(f.sha256) == 64
        assert f.path.exists()


def test_thermal_receipt_dimensions_80mm_and_58mm() -> None:
    r80 = generate_thermal_receipt(seed=1, paper_width_mm=80, printer_dpi=203, camera_capture=False)
    r58 = generate_thermal_receipt(seed=2, paper_width_mm=58, printer_dpi=203, camera_capture=False)
    r80_cam = generate_thermal_receipt(seed=3, paper_width_mm=80, printer_dpi=203, camera_capture=True, occlude_l3=True)
    assert 570 <= r80.image.width <= 660
    assert 380 <= r58.image.width <= 470
    assert r80.image.height > r80.image.width * 1.3
    assert r58.image.height > r58.image.width * 1.3
    assert r80_cam.image.height > r80_cam.image.width * 1.3
    assert r80_cam.occluder_bbox is not None


def test_path2_coverage_binarization_threshold_sensitivity() -> None:
    img = Image.new("L", (200, 100), 255)
    draw = ImageDraw.Draw(img)
    for y in range(10, 90, 10):
        draw.line([(10, y), (190, y)], fill=140, width=3)

    bw_low = binarize_path2_coverage(img, threshold_t=115, seed=7)
    bw_high = binarize_path2_coverage(img, threshold_t=170, seed=7)
    ink_low = float(np.mean(np.asarray(bw_low) == 0))
    ink_high = float(np.mean(np.asarray(bw_high) == 0))
    assert ink_high > ink_low


def test_non_enum_currency_validates_as_other() -> None:
    res = generate_thermal_receipt(seed=10, currency_mode="other", camera_capture=False)
    assert res.ground_truth.currency == "OTHER"
    validated = DocRecord.model_validate(res.ground_truth.model_dump())
    assert validated.currency == "OTHER"


def test_paired_cluster_bootstrap_deterministic() -> None:
    cids = ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4"]
    f1_new = [0.8, 0.9, 0.7, 0.8, 0.85, 0.9, 0.75, 0.8]
    f1_base = [0.5, 0.6, 0.4, 0.5, 0.55, 0.6, 0.45, 0.5]
    out = paired_cluster_bootstrap(cids, f1_new, f1_base, n_replicates=500, seed=42)
    assert abs(out["delta_f1"] - 0.3) < 1e-5
    assert out["ci_low"] > 0.0
    assert out["ci_high"] >= out["ci_low"]
