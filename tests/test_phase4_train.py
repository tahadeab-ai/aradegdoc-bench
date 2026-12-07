"""Phase 4 tests for the Kaggle T4x2 Qwen3.5-2B 16-bit LoRA training notebook."""

from __future__ import annotations

import json
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_DIR = _REPO_ROOT / "notebooks" / "train"
_NOTEBOOK_PATH = _TRAIN_DIR / "04_train_qwen35_2b_lora_t4x2.ipynb"
_METADATA_PATH = _TRAIN_DIR / "kernel-metadata.json"


def test_phase4_train_notebook_valid_and_safe() -> None:
    raw = _NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw)

    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) >= 7

    assert not re.search(r"\b(hf_|ghp_)[A-Za-z0-9]{16,}", raw), "Potential secret token found!"

    full_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"]
    )
    assert "/kaggle/input/hf-token-secret/hf_token.txt" in full_source
    assert "resolve_latest_hf_checkpoint" in full_source
    assert "ResumableJSONLWriter" in full_source
    assert "cluster_bootstrap_ci" in full_source
    assert "load_in_4bit = False" in full_source
    assert "LoraConfig" in full_source
    assert 'hub_strategy="checkpoint"' in full_source
    assert "tahadhiab/aradegdoc-vlm" in full_source


def test_phase4_train_kernel_metadata() -> None:
    meta = json.loads(_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["id"] == "tahadhiab/aradegdoc-phase-4-train-qwen3-5-2b-lora-t4x2"
    assert meta["code_file"] == "04_train_qwen35_2b_lora_t4x2.ipynb"
    assert meta["enable_gpu"] is True
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True
    assert "tahadhiab/hf-token-secret" in meta["dataset_sources"]
