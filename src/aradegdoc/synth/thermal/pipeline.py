"""End-to-end physics-inspired thermal POS receipt generator."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader
from PIL import Image, ImageDraw, ImageFont

from aradegdoc.schema import DocRecord
from aradegdoc.synth.fonts import select_arabic_font
from aradegdoc.synth.thermal.binarize import binarize_path1_noaa_from_pdf, binarize_path2_coverage
from aradegdoc.synth.thermal.camera import apply_smartphone_camera
from aradegdoc.synth.thermal.print_defects import apply_print_defects

POS_TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates" / "pos"

_NON_ENUM_CURRENCIES: tuple[str, ...] = ("EGP", "L.E.", "ج.م", "EUR", "€", "KWD")
_ENUM_CURRENCIES: tuple[str, ...] = ("SAR", "YER", "AED", "USD")


@dataclass(frozen=True)
class ThermalReceiptResult:
    image: Image.Image
    ground_truth: DocRecord
    provenance: dict[str, Any]
    occluder_bbox: tuple[int, int, int, int] | None = None


def _render_html_to_pdf_bytes(html: str) -> bytes | None:
    try:
        from weasyprint import HTML

        return HTML(string=html).write_pdf()
    except (ImportError, OSError):
        return None


def _pillow_fallback_gray(width_px: int, lines: list[str], font_path: Path | None) -> Image.Image:
    h = max(320, 40 + len(lines) * 26)
    img = Image.new("L", (width_px, h), 255)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(str(font_path), 16) if font_path else ImageFont.load_default()
    except (ImportError, OSError):
        font = ImageFont.load_default()
    y = 16
    for line in lines:
        draw.text((12, y), line, fill=0, font=font)
        y += 24
    return img


def generate_thermal_receipt(
    *,
    seed: int = 42,
    template_name: str | None = None,
    paper_width_mm: int | None = None,
    printer_dpi: int | None = None,
    binarization_path: int | None = None,
    threshold_t: int | None = None,
    camera_capture: bool = True,
    occlude_l3: bool = False,
    currency_mode: str | None = None,
) -> ThermalReceiptResult:
    """Generate a single synthetic thermal POS receipt with frozen-schema DocRecord."""
    rng = random.Random(seed)

    # Geometry distribution: 60% 80mm@203, 25% 58mm@203, 15% 80mm@300
    if paper_width_mm is None or printer_dpi is None:
        r = rng.random()
        if r < 0.60:
            paper_width_mm, printer_dpi = 80, 203
        elif r < 0.85:
            paper_width_mm, printer_dpi = 58, 203
        else:
            paper_width_mm, printer_dpi = 80, 300

    if template_name is None:
        if paper_width_mm == 58:
            template_name = "pos_bakery_58mm.html"
        else:
            template_name = rng.choice(
                ["pos_supermarket_80mm.html", "pos_pharmacy_80mm.html", "pos_cafe_80mm.html"]
            )

    if binarization_path is None:
        binarization_path = 1 if rng.random() < 0.5 else 2
    if threshold_t is None:
        threshold_t = rng.randint(110, 175)

    # Currency contract: ~35% OTHER, ~40% enum, ~25% null
    if currency_mode is None:
        cr = rng.random()
        currency_mode = "other" if cr < 0.35 else ("enum" if cr < 0.75 else "absent")

    if currency_mode == "other":
        currency_display = rng.choice(_NON_ENUM_CURRENCIES)
        gt_currency = "OTHER"
    elif currency_mode == "enum":
        currency_display = rng.choice(_ENUM_CURRENCIES)
        gt_currency = currency_display
    else:
        currency_display = ""
        gt_currency = None

    font = select_arabic_font(seed)
    font_family = font.family if font else "Noto Sans Arabic"

    vendor_name = rng.choice(["سوبر ماركت النور", "صيدلية الشفاء", "مخبز البركة", "مقهى الأصالة"])
    doc_id = f"POS-{rng.randint(10000, 99999)}"
    date_iso = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    total_num = round(rng.uniform(18.0, 240.0), 2)
    tax_num = round(total_num * 0.15 / 1.15, 2)
    subtotal = round(total_num - tax_num, 2)
    total_raw = f"{total_num:.2f}"

    items = [
        {"name": "مياه معدنية / Water", "qty": 2, "price": "2.00", "total": "4.00"},
        {"name": "خبز طازج / Bread", "qty": 1, "price": f"{subtotal - 4.0:.2f}", "total": f"{subtotal - 4.0:.2f}"},
    ]

    env = Environment(loader=FileSystemLoader(str(POS_TEMPLATES_DIR)), autoescape=True)
    tmpl = env.get_template(template_name)
    html = tmpl.render(
        paper_width_mm=paper_width_mm,
        font_family=font_family,
        vendor_name=vendor_name,
        document_id=doc_id,
        date_raw=date_iso,
        items=items,
        subtotal=f"{subtotal:.2f}",
        tax_raw=f"{tax_num:.2f}",
        total_raw=total_raw,
        currency_display=currency_display,
        cash_paid=f"{total_num + 10.0:.2f}",
        change_due="10.00",
    )

    target_width_px = round((paper_width_mm / 25.4) * printer_dpi)
    pdf_bytes = _render_html_to_pdf_bytes(html)
    if pdf_bytes is not None:
        if binarization_path == 1:
            bw = binarize_path1_noaa_from_pdf(pdf_bytes, printer_dpi)
        else:
            import fitz

            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            try:
                pix = doc[0].get_pixmap(dpi=printer_dpi * 2, colorspace=fitz.csGRAY, alpha=False)
                gray_2x = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            finally:
                doc.close()
            bw = binarize_path2_coverage(gray_2x, threshold_t=threshold_t, seed=seed)
    else:
        lines = [
            vendor_name,
            f"Inv: {doc_id}  Date: {date_iso}",
            "--------------------------------",
            f"Subtotal: {subtotal:.2f}",
            f"VAT: {tax_num:.2f}",
            f"TOTAL: {total_raw} {currency_display}".strip(),
        ]
        if binarization_path == 1:
            gray = _pillow_fallback_gray(target_width_px, lines, font.path if font else None)
            bw = gray.point(lambda p: 0 if p < 128 else 255, mode="L")
        else:
            gray_2x = _pillow_fallback_gray(target_width_px * 2, lines, font.path if font else None)
            bw = binarize_path2_coverage(gray_2x, threshold_t=threshold_t, seed=seed)

    bw = apply_print_defects(bw, seed=seed)

    occluder_bbox = None
    if camera_capture:
        out_img, occluder_bbox = apply_smartphone_camera(bw, seed=seed, occlude_l3=occlude_l3)
    else:
        out_img = bw.convert("RGB")

    gt = DocRecord(
        doc_type="receipt",
        vendor_or_org=vendor_name,
        document_id=doc_id,
        date_raw=date_iso,
        date_iso=date_iso,
        total_raw=total_raw,
        total_numeric=total_num,
        currency=gt_currency,
        tax_numeric=tax_num,
        has_handwriting=False,
        line_items=[],
    )

    provenance = {
        "source_tag": "thermal_pos_v2_1",
        "template_name": template_name,
        "font_family": font_family,
        "font_sha256": font.sha256 if font else None,
        "paper_width_mm": paper_width_mm,
        "printer_dpi": printer_dpi,
        "binarization_path": binarization_path,
        "threshold_T": threshold_t,
    }
    return ThermalReceiptResult(
        image=out_img,
        ground_truth=gt,
        provenance=provenance,
        occluder_bbox=occluder_bbox,
    )
