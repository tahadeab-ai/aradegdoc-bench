"""Thermal printhead defects: dead vertical dots, horizontal banding, dot dropout/gain, fading."""

from __future__ import annotations

import numpy as np
from PIL import Image


def apply_print_defects(img: Image.Image, *, seed: int) -> Image.Image:
    """Apply realistic 1-bit thermal printhead defects to a monochrome L-mode image."""
    arr = np.asarray(img.convert("L"), dtype=np.uint8).copy()
    h, w = arr.shape
    rng = np.random.default_rng(seed)

    # 1. Dead vertical printhead dots (1px white streaks)
    n_dead = int(rng.integers(1, 4))
    for _ in range(n_dead):
        x = int(rng.integers(0, w))
        arr[:, x] = 255

    # 2. Subtle horizontal banding (paper feed / heater duty cycle)
    band_y = int(rng.integers(0, max(1, h - 12)))
    band_h = int(rng.integers(4, 12))
    band_mask = rng.random((min(band_h, h - band_y), w)) < 0.12
    arr[band_y : band_y + band_mask.shape[0]][band_mask] = 255

    # 3. Dot dropout (ink -> white) and slight dot gain (white adjacent to ink -> ink)
    dropout = (arr == 0) & (rng.random((h, w)) < 0.015)
    arr[dropout] = 255

    return Image.fromarray(arr, mode="L")
