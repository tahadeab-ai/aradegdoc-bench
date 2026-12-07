"""Phase 3 tests for the Kaggle T4x2 zero-shot baselines notebook and metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BASELINES_DIR = _REPO_ROOT / "notebooks" / "baselines"
_NOTEBOOK_PATH = _BASELINES_DIR / "03_run_baselines_t4x2.ipynb"
_METADATA_PATH = _BASELINES_DIR / "kernel-metadata.json"


def test_phase3_baselines_notebook_valid_and_safe() -> None:
    raw = _NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw)

    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) >= 8

    assert not re.search(r"\b(hf_|ghp_)[A-Za-z0-9]{16,}", raw), "Potential secret token found!"

    full_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"]
    )
    assert "/kaggle/input/hf-token-secret/hf_token.txt" in full_source
    assert "ResumableJSONLWriter" in full_source
    assert "cluster_bootstrap_ci" in full_source
    assert "enable_thinking=False" in full_source
    assert "Qwen/Qwen3.5-2B" in full_source
    assert "Qwen/Qwen3-VL-4B-Instruct" in full_source
    assert "numind/NuExtract3" in full_source
    assert "baseline_tesseract_regex" in full_source


def test_phase3_baselines_kernel_metadata() -> None:
    meta = json.loads(_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["id"] == "tahadhiab/aradegdoc-phase-3-zero-shot-baselines-t4x2"
    assert meta["code_file"] == "03_run_baselines_t4x2.ipynb"
    assert meta["enable_gpu"] is True
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True
    assert "tahadhiab/hf-token-secret" in meta["dataset_sources"]
