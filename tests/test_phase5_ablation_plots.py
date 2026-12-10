"""Phase 5 tests for Unsharp-Mask ablation notebook and publication plotting."""

from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image

from aradegdoc.plots import generate_all_figures

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ABLATION_DIR = _REPO_ROOT / "notebooks" / "ablation"
_NOTEBOOK_PATH = _ABLATION_DIR / "05_ablation_unsharp.ipynb"
_METADATA_PATH = _ABLATION_DIR / "kernel-metadata.json"


def test_phase5_ablation_notebook_valid_and_safe() -> None:
    raw = _NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw)

    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) >= 4

    assert not re.search(r"\b(hf_|ghp_)[A-Za-z0-9]{16,}", raw), "Potential secret token found!"

    full_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"]
    )
    assert "UnsharpMask(radius=2, percent=150, threshold=3)" in full_source
    assert "load_in_4bit = False" in full_source
    assert "ResumableJSONLWriter" in full_source
    assert "tahadhiab/aradegdoc-vlm" in full_source


def test_phase5_ablation_kernel_metadata() -> None:
    meta = json.loads(_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["id"] == "tahadhiab/aradegdoc-phase-5-unsharp-mask-ablation-t4x2"
    assert meta["enable_gpu"] is True
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True


def test_generate_all_figures_creates_valid_pngs(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    figures_dir = tmp_path / "figures"
    artifacts_dir.mkdir()

    per_level = {
        lvl: {
            "kv_f1": 0.6,
            "over_extraction_rate_overall": 0.05,
            "false_abstention_rate": 0.02,
        }
        for lvl in ("L0", "L1", "L2", "L3")
    }
    base_payload = {
        "metrics": {
            "kv_f1": 0.6,
            "over_extraction_rate_overall": 0.05,
            "false_abstention_rate": 0.02,
        },
        "per_level": per_level,
        "bootstrap_ci": {"kv_f1": {"point_estimate": 0.6, "ci_low": 0.57, "ci_high": 0.63}},
    }
    for name in (
        "baseline_qwen35_2b_fp16_summary.json",
        "aradegdoc_vlm_2b_lora_summary.json",
    ):
        (artifacts_dir / name).write_text(json.dumps(base_payload), encoding="utf-8")

    ablation_payload = {
        "per_level": {
            "L2": {"kv_f1": 0.64, "over_extraction_rate_overall": 0.01},
            "L3": {"kv_f1": 0.69, "over_extraction_rate_overall": 0.07},
        },
        "raw_per_level": {
            "L2": {"kv_f1": 0.63, "over_extraction_rate_overall": 0.00},
            "L3": {"kv_f1": 0.68, "over_extraction_rate_overall": 0.08},
        },
    }
    (artifacts_dir / "aradegdoc_vlm_2b_unsharp_summary.json").write_text(
        json.dumps(ablation_payload), encoding="utf-8"
    )

    out_paths = generate_all_figures(artifacts_dir, figures_dir)
    assert len(out_paths) == 3
    for p in out_paths:
        assert p.exists()
        with Image.open(p) as im:
            assert im.width > 100 and im.height > 100
