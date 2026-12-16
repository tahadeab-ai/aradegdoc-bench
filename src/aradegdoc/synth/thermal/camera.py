"""Smartphone camera capture simulation: paper texture, curl/perspective, shadow, glare, tabletop, L3 occlusion."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def apply_smartphone_camera(
    bw_img: Image.Image,
    *,
    seed: int,
    occlude_l3: bool = False,
    target_bbox_px: tuple[int, int, int, int] | None = None,
) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
    """Simulate smartphone capture of a thermal receipt on a dark tabletop."""
    rng = np.random.default_rng(seed)
    w, h = bw_img.size

    # Convert 1-bit thermal to slightly warm off-white paper
    gray = np.asarray(bw_img.convert("L"), dtype=np.float32)
    paper_r = np.where(gray < 128, 28.0, 244.0)
    paper_g = np.where(gray < 128, 30.0, 242.0)
    paper_b = np.where(gray < 128, 34.0, 236.0)
    rgb = np.stack([paper_r, paper_g, paper_b], axis=-1)

    # Crinkled shadow gradient
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1.0 - 0.14 * ((xx / max(1, w)) * 0.6 + (yy / max(1, h)) * 0.4)
    rgb = np.clip(rgb * grad[..., None], 0, 255)

    # Subtle specular glare spot
    gx, gy = float(rng.uniform(0.2, 0.8) * w), float(rng.uniform(0.2, 0.8) * h)
    dist2 = ((xx - gx) ** 2 + (yy - gy) ** 2) / (max(w, h) ** 2)
    glare = 22.0 * np.exp(-dist2 * 18.0)
    rgb = np.clip(rgb + glare[..., None], 0, 255).astype(np.uint8)

    receipt = Image.fromarray(rgb, mode="RGB")

    # Mild rotation / perspective-like tilt
    angle = float(rng.uniform(-2.2, 2.2))
    pad = 24
    bg_color = (int(rng.integers(28, 52)), int(rng.integers(24, 46)), int(rng.integers(22, 42)))
    canvas = Image.new("RGB", (w + 2 * pad, h + 2 * pad), bg_color)
    rotated = receipt.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg_color)
    canvas.paste(rotated, (pad, pad))

    occluder_bbox: tuple[int, int, int, int] | None = None
    if occlude_l3:
        if target_bbox_px is None:
            raise ValueError("target_bbox_px is required when occlude_l3=True")
        draw = ImageDraw.Draw(canvas)
        cw, ch = canvas.size
        tx1, ty1, tx2, ty2 = target_bbox_px
        ox1 = max(0, tx1 + pad - 5)
        oy1 = max(0, ty1 + pad - 5)
        ox2 = min(cw - 1, tx2 + pad + 5)
        oy2 = min(ch - 1, ty2 + pad + 5)
        draw.rectangle([ox1, oy1, ox2, oy2], fill=(22, 22, 24))
        occluder_bbox = (ox1, oy1, ox2, oy2)

    # Slight camera defocus
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=0.35))
    return canvas, occluder_bbox
