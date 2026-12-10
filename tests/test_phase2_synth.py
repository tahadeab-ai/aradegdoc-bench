"""Phase 2 tests for synthetic Arabic/bilingual generator, L0-L3 degradation, and splits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from aradegdoc.schema import BenchmarkSample
from aradegdoc.synth.generator import (
    TEMPLATE_SPECS,
    VENDOR_POOLS,
    _shape_arabic_for_pillow,
    generate_base_document,
    generate_synthetic_dataset,
)
from aradegdoc.synth.splits import assign_disjoint_splits, verify_zero_leakage


def test_templates_and_disjoint_vendor_pools() -> None:
    assert len(TEMPLATE_SPECS) >= 6
    all_vendors: list[str] = []
    for tpl_id in TEMPLATE_SPECS:
        pool = VENDOR_POOLS[tpl_id]
        assert len(pool) >= 2
        all_vendors.extend(pool)
    assert len(all_vendors) >= 12
    # Vendor pools must be strictly disjoint across templates
    assert len(all_vendors) == len(set(all_vendors))


def test_generate_48_samples_and_verify_zero_leakage(tmp_path: Path) -> None:
    samples = generate_synthetic_dataset(tmp_path, num_base_docs=12, seed=42)
    assert len(samples) == 48

    templates_seen = {s.metadata.template_id for s in samples}
    assert templates_seen == set(TEMPLATE_SPECS.keys())

    l3_illegible_count = 0
    for s in samples:
        validated = BenchmarkSample.model_validate(s.model_dump())
        img_path = tmp_path / "images" / f"{validated.metadata.sample_id}.png"
        assert img_path.exists()
        with Image.open(img_path) as im:
            assert im.mode == "RGB"
            assert im.size == (768, 1024)

        if validated.metadata.degradation_level == "L3":
            illegible_fields = [
                k for k, st in validated.metadata.field_states.items() if st == "illegible"
            ]
            assert len(illegible_fields) >= 1
            for k in illegible_fields:
                assert getattr(validated.ground_truth, k) is None
                assert validated.metadata.readable_at_L0[k] is True
                assert k in validated.metadata.occluder_bboxes
                l3_illegible_count += 1

    assert l3_illegible_count >= 12

    manifest_path = tmp_path / "font_manifest.json"
    assert manifest_path.exists()
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_data.get("renderer") in ("pillow_reshaped", "weasyprint")
    assert len(manifest_data.get("fonts", [])) >= 1

    splits = assign_disjoint_splits(samples, train_ratio=0.75, val_ratio=0.10, seed=42)
    assert len(splits["train"]) > 0
    assert len(splits["val"]) > 0
    assert len(splits["test"]) > 0
    assert sum(len(v) for v in splits.values()) == 48
    verify_zero_leakage(splits)


def test_pillow_arabic_reshaping_preserves_logical_ground_truth() -> None:
    logical = "استمارة مراجعة عيادة"
    visual = _shape_arabic_for_pillow(logical)
    assert visual != logical
    # Reshaped visual string contains Arabic Presentation Forms-B (U+FE70..U+FEFF)
    assert any("\ufe70" <= ch <= "\ufeff" for ch in visual)

    _, sample_l0, _ = generate_base_document("rtl_check_0001", "form_clinic_intake", seed=42)
    vendor = sample_l0.ground_truth.vendor_or_org or ""
    # Ground truth must remain in logical Unicode order (no presentation forms)
    assert not any("\ufe70" <= ch <= "\ufeff" for ch in vendor)


def test_require_weasyprint_raises_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "weasyprint":
            raise ImportError("mocked missing weasyprint")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="WeasyPrint is required"):
        generate_base_document("wp_req_0001", "inv_zatca_ar_en", seed=42, require_weasyprint=True)


def test_verify_zero_leakage_catches_overlap(tmp_path: Path) -> None:
    samples = generate_synthetic_dataset(tmp_path, num_base_docs=6, levels=("L0",), seed=7)
    bad_splits = {
        "train": samples[:3],
        "val": [samples[0]],
        "test": samples[3:],
    }
    with pytest.raises(AssertionError):
        verify_zero_leakage(bad_splits)
