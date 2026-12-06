"""Deterministic graded degradation pipeline (L0-L3) for AraDegDoc-Bench."""

from __future__ import annotations

import io
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from aradegdoc.schema import (
    BenchmarkSample,
    DegradationLevel,
    DocRecord,
    FieldState,
    SampleMetadata,
)

_OCCLUDABLE_FIELDS: tuple[str, ...] = (
    "tax_numeric",
    "document_id",
    "date_raw",
    "handwritten_note",
)


def _add_paper_grain(img: Image.Image, rng: random.Random, sigma: float) -> Image.Image:
    """Add subtle deterministic Gaussian paper grain noise."""
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    arr = np.asarray(img, dtype=np.float32)
    noise = np_rng.normal(0.0, sigma, size=arr.shape)
    noisy = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(noisy, mode="RGB")


def _apply_directional_shadow(
    img: Image.Image,
    rng: random.Random,
    min_factor: float,
    max_factor: float = 1.0,
) -> Image.Image:
    """Apply an uneven directional lighting/shadow gradient across the page."""
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    x_grad = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    if rng.random() < 0.5:
        x_grad = 1.0 - x_grad
    if rng.random() < 0.5:
        y_grad = 1.0 - y_grad
    alpha = rng.uniform(0.3, 0.7)
    grad = alpha * x_grad + (1.0 - alpha) * y_grad
    factor = min_factor + (max_factor - min_factor) * grad
    shaded = np.clip(arr * factor[:, :, None], 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(shaded, mode="RGB")


def _jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    """Compress and decode image via JPEG at the given quality."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _draw_occluder(
    img: Image.Image,
    bbox: tuple[int, int, int, int],
    rng: random.Random,
) -> Image.Image:
    """Draw a realistic ink smudge, glare patch, or coffee-stain occluder over bbox."""
    out = img.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    x, y, w, h = bbox
    x0 = max(0, x - 4)
    y0 = max(0, y - 4)
    x1 = min(out.width, x + w + 4)
    y1 = min(out.height, y + h + 4)

    kind = rng.choice(("ink_smudge", "glare", "coffee_stain"))
    if kind == "ink_smudge":
        draw.rectangle([x0, y0, x1, y1], fill=(18, 18, 22, 245))
        for _ in range(4):
            rx0 = rng.randint(x0, max(x0, x1 - 12))
            ry0 = rng.randint(y0, max(y0, y1 - 8))
            draw.ellipse([rx0, ry0, rx0 + rng.randint(14, 42), ry0 + rng.randint(10, 22)], fill=(12, 12, 14, 240))
    elif kind == "glare":
        draw.rectangle([x0, y0, x1, y1], fill=(252, 252, 248, 245))
    else:
        draw.rectangle([x0, y0, x1, y1], fill=(92, 62, 34, 238))
        draw.ellipse([x0 - 6, y0 - 4, x1 + 6, y1 + 4], fill=(78, 50, 26, 230))
    return out


def _apply_perspective_tilt(
    img: Image.Image,
    angle_deg: float,
    tilt_strength: float,
    rng: random.Random,
    fillcolor: tuple[int, int, int],
) -> Image.Image:
    """Apply combined rotation and subtle perspective warp."""
    rotated = img.rotate(angle_deg, resample=Image.Resampling.BILINEAR, fillcolor=fillcolor)
    if tilt_strength <= 0.0:
        return rotated
    w, h = rotated.size
    dx = int(w * tilt_strength * rng.uniform(0.5, 1.0))
    dy = int(h * tilt_strength * rng.uniform(0.3, 0.8))
    # Gentle affine-like perspective shear
    coeffs = (
        1.0,
        dx / max(1, h) * (1 if rng.random() < 0.5 else -1),
        -dx * 0.25,
        dy / max(1, w) * (1 if rng.random() < 0.5 else -1),
        1.0,
        -dy * 0.25,
        0.0,
        0.0,
    )
    return rotated.transform((w, h), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BILINEAR, fillcolor=fillcolor)


def degrade_document(
    image: Image.Image,
    sample_l0: BenchmarkSample,
    field_bboxes: dict[str, tuple[int, int, int, int]],
    level: DegradationLevel,
    seed: int,
) -> tuple[Image.Image, BenchmarkSample]:
    """Apply deterministic L0-L3 degradation and return (degraded_image, updated_sample)."""
    rng = random.Random(seed)
    meta = sample_l0.metadata
    gt_data: dict[str, Any] = sample_l0.ground_truth.model_dump()
    field_states: dict[str, FieldState] = dict(meta.field_states)
    readable_at_l0: dict[str, bool] = dict(meta.readable_at_L0)
    occluder_bboxes: dict[str, tuple[int, int, int, int]] = {}

    if level == "L0":
        out_img = image.convert("RGB").copy()
    elif level == "L1":
        out_img = image.convert("RGB")
        out_img = out_img.rotate(
            rng.uniform(-1.5, 1.5),
            resample=Image.Resampling.BILINEAR,
            fillcolor=(246, 245, 240),
        )
        out_img = _add_paper_grain(out_img, rng, sigma=4.0)
        out_img = _jpeg_roundtrip(out_img, quality=75)
    elif level == "L2":
        out_img = image.convert("RGB")
        out_img = _apply_perspective_tilt(
            out_img,
            angle_deg=rng.uniform(-3.5, 3.5),
            tilt_strength=0.015,
            rng=rng,
            fillcolor=(232, 230, 224),
        )
        out_img = _apply_directional_shadow(out_img, rng, min_factor=0.72, max_factor=1.0)
        out_img = out_img.filter(ImageFilter.GaussianBlur(radius=0.9))
        out_img = _jpeg_roundtrip(out_img, quality=50)
    else:
        # L3: severe degradation + targeted occlusion over 1-2 present scalar fields
        out_img = image.convert("RGB")
        candidates = [
            f
            for f in _OCCLUDABLE_FIELDS
            if field_states.get(f) == "present" and f in field_bboxes
        ]
        if not candidates:
            candidates = [
                f
                for f, st in field_states.items()
                if st == "present" and f in field_bboxes
            ]

        n_occlude = min(len(candidates), rng.choice((1, 2))) if candidates else 0
        chosen = rng.sample(candidates, k=n_occlude) if n_occlude > 0 else []
        for field_name in chosen:
            bbox = field_bboxes[field_name]
            out_img = _draw_occluder(out_img, bbox, rng)
            field_states[field_name] = "illegible"
            gt_data[field_name] = None
            readable_at_l0[field_name] = True
            occluder_bboxes[field_name] = bbox

        out_img = _apply_perspective_tilt(
            out_img,
            angle_deg=rng.uniform(-6.0, 6.0),
            tilt_strength=0.025,
            rng=rng,
            fillcolor=(215, 212, 206),
        )
        out_img = _apply_directional_shadow(out_img, rng, min_factor=0.55, max_factor=0.95)
        out_img = ImageEnhance.Contrast(out_img).enhance(0.75)
        out_img = out_img.filter(ImageFilter.GaussianBlur(radius=1.6))
        out_img = _jpeg_roundtrip(out_img, quality=30)

    new_sample = BenchmarkSample.model_validate(
        {
            "metadata": SampleMetadata(
                sample_id=f"{meta.base_doc_id}_{level}",
                base_doc_id=meta.base_doc_id,
                degradation_level=level,
                template_id=meta.template_id,
                font_id=meta.font_id,
                writer_id=meta.writer_id,
                source_split=meta.source_split,
                seed=seed,
                field_states=field_states,
                readable_at_L0=readable_at_l0,
                occluder_bboxes=occluder_bboxes,
                consent_redacted=meta.consent_redacted,
            ),
            "ground_truth": DocRecord.model_validate(gt_data),
        }
    )
    return out_img, new_sample
