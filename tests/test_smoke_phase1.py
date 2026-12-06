"""Phase 1 tests for prompts, CPU-only 20-sample smoke generator, and Kaggle notebook."""

from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image

from aradegdoc.prompts import SYSTEM_PROMPT, build_extraction_prompt
from aradegdoc.schema import BenchmarkSample
from aradegdoc.synth.smoke_20 import generate_smoke_20

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NOTEBOOK_PATH = _REPO_ROOT / "notebooks" / "01_kaggle_t4x2_smoke_test.ipynb"


def test_prompts_structure() -> None:
    assert "null" in SYSTEM_PROMPT
    assert "٠-٩" in SYSTEM_PROMPT
    assert "date_iso" in SYSTEM_PROMPT
    prompt = build_extraction_prompt()
    assert "DocRecord" in prompt
    assert "total_numeric" in prompt
    assert "line_items" in prompt


def test_generate_smoke_20(tmp_path: Path) -> None:
    samples = generate_smoke_20(tmp_path, seed=42)
    assert len(samples) == 20

    base_ids = {s.metadata.base_doc_id for s in samples}
    levels = {s.metadata.degradation_level for s in samples}
    assert len(base_ids) == 5
    assert levels == {"L0", "L1", "L2", "L3"}

    all_states: set[str] = set()
    for s in samples:
        assert isinstance(s, BenchmarkSample)
        img_path = tmp_path / "images" / f"{s.metadata.sample_id}.png"
        assert img_path.exists(), f"Missing PNG: {img_path}"
        with Image.open(img_path) as im:
            assert im.size == (768, 1024)
            assert im.mode == "RGB"
        all_states.update(s.metadata.field_states.values())

    assert "absent" in all_states
    assert "illegible" in all_states

    jsonl_lines = (tmp_path / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == 20
    for line in jsonl_lines:
        BenchmarkSample.model_validate_json(line)


def test_kaggle_notebook_valid_and_safe() -> None:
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
    assert "kaggle_secrets" in full_source
    assert "Qwen3.5" in full_source
    assert "load_in_4bit" in full_source
    assert 'assert not ("Qwen3.5" in model_id and load_in_4bit)' in full_source
