"""Phase 2B tests for the Kaggle CPU dataset-build notebook and kernel metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NOTEBOOK_DIR = _REPO_ROOT / "notebooks" / "build_dataset"
_NOTEBOOK_PATH = _NOTEBOOK_DIR / "02_build_and_push_dataset.ipynb"
_METADATA_PATH = _NOTEBOOK_DIR / "kernel-metadata.json"


def test_phase2b_notebook_valid_and_safe() -> None:
    raw = _NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw)

    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) >= 6

    assert not re.search(r"\b(hf_|ghp_)[A-Za-z0-9]{16,}", raw), "Potential secret token found!"

    full_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"]
    )
    assert "/kaggle/input/hf-token-secret/hf_token.txt" in full_source
    assert "kaggle_secrets" in full_source
    assert "verify_zero_leakage" in full_source
    assert "BenchmarkSample.model_validate" in full_source
    assert "tahadhiab/aradegdoc-bench" in full_source


def test_phase2b_kernel_metadata_cpu_only() -> None:
    meta = json.loads(_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["id"] == "tahadhiab/aradegdoc-phase-2b-build-dataset-cpu"
    assert meta["code_file"] == "02_build_and_push_dataset.ipynb"
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True
    assert "tahadhiab/hf-token-secret" in meta["dataset_sources"]
