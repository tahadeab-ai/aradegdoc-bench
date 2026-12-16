"""Two-path 1-bit thermal binarization (native AA-off and 2x coverage-based)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def binarize_path1_noaa_from_pdf(pdf_bytes: bytes, dpi: int) -> Image.Image:
    """Path 1: Native printer DPI with PyMuPDF anti-aliasing disabled, then 1-bit."""
    import fitz

    prev_aa = fitz.TOOLS.set_aa_level(0)
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            page = doc[0]
            pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
            gray = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        finally:
            doc.close()
    finally:
        fitz.TOOLS.set_aa_level(prev_aa)
    arr = np.asarray(gray, dtype=np.uint8)
    bw = np.where(arr < 128, 0, 255).astype(np.uint8)
    return Image.fromarray(bw, mode="L")


def binarize_path2_coverage(
    gray_2x: Image.Image,
    *,
    threshold_t: int,
    seed: int,
) -> Image.Image:
    """Path 2: Area-downsample 2x grayscale to native DPI, apply smooth thermal-density map, threshold at T."""
    w, h = gray_2x.size
    native = gray_2x.resize((max(1, w // 2), max(1, h // 2)), resample=Image.Resampling.BOX)
    arr = np.asarray(native, dtype=np.float32)

    rng = np.random.default_rng(seed)
    # Smooth spatial thermal-density variation (+/- 10)
    nh, nw = arr.shape
    coarse = rng.uniform(-10.0, 10.0, size=(max(2, nh // 32), max(2, nw // 32))).astype(np.float32)
    density_map = np.asarray(
        Image.fromarray(coarse).resize((nw, nh), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    bw = np.where((arr + density_map) < float(threshold_t), 0, 255).astype(np.uint8)
    return Image.fromarray(bw, mode="L")
