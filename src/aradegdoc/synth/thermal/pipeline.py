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
        pass

    import subprocess
    import tempfile

    browsers = (
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    )
    browser = next((b for b in browsers if b.exists()), None)
    if browser is None:
        return None

    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "receipt.html"
        pdf_path = Path(tmp) / "receipt.pdf"
        html_path.write_text(html, encoding="utf-8")
        try:
            subprocess.run(
                [
                    str(browser),
                    "--headless=new",
                    "--disable-gpu",
                    "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}",
                    html_path.as_uri(),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if not pdf_path.exists():
            return None
        return pdf_path.read_bytes()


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
    if font is None:
        raise RuntimeError("No Arabic .ttf font found in assets/fonts/ or system font dirs.")
    font_family = font.family
    font_uri = font.path.resolve().as_uri()

    vendor_name = rng.choice(["سوبر ماركت النور", "صيدلية الشفاء", "مخبز البركة", "مقهى الأصالة"])
    doc_id = f"POS-{rng.randint(10000, 99999)}"
    date_iso = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    total_num = round(rng.uniform(18.0, 240.0), 2)
    tax_num = round(total_num * 0.15 / 1.15, 2)
    subtotal = round(total_num - tax_num, 2)
    total_raw = f"{total_num:.2f}"

    items = [
        {"name": "مياه معدنية / Water", "qty": "٢", "total": "4.00"},
        {"name": "خبز طازج / Fresh Bread", "qty": "1", "total": "6.50"},
        {"name": "حليب طازج / Fresh Milk", "qty": "2", "total": "14.00"},
        {"name": "قهوة عربية / Arabic Coffee", "qty": "1", "total": "28.50"},
        {"name": "شاي أخضر / Green Tea", "qty": "1", "total": f"{max(1.0, subtotal - 53.0):.2f}"},
    ]

    env = Environment(loader=FileSystemLoader(str(POS_TEMPLATES_DIR)), autoescape=True)
    tmpl = env.get_template(template_name)
    html = tmpl.render(
        paper_width_mm=paper_width_mm,
        font_family=font_family,
        font_uri=font_uri,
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

    pdf_bytes = _render_html_to_pdf_bytes(html)
    if pdf_bytes is None:
        raise RuntimeError("WeasyPrint is required for thermal POS rendering (Pillow fallback disabled).")

    import pymupdf as fitz

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = doc[0]
        if not page.get_fonts():
            raise RuntimeError("Rendered PDF has no embedded fonts.")
        target_bbox_px: tuple[int, int, int, int] | None = None
        if occlude_l3:
            rects = page.search_for(total_raw)
            if not rects:
                raise RuntimeError(f"Could not locate target field {total_raw!r} in PDF for L3 occlusion.")
            r0 = rects[0]
            scale = printer_dpi / 72.0
            target_bbox_px = (
                int(r0.x0 * scale),
                int(r0.y0 * scale),
                int(r0.x1 * scale),
                int(r0.y1 * scale),
            )
        if binarization_path == 1:
            bw = binarize_path1_noaa_from_pdf(pdf_bytes, printer_dpi)
        else:
            pix = page.get_pixmap(dpi=printer_dpi * 2, colorspace=fitz.csGRAY, alpha=False)
            gray_2x = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            bw = binarize_path2_coverage(gray_2x, threshold_t=threshold_t, seed=seed)
    finally:
        doc.close()

    bw = apply_print_defects(bw, seed=seed)

    occluder_bbox = None
    if camera_capture:
        out_img, occluder_bbox = apply_smartphone_camera(
            bw, seed=seed, occlude_l3=occlude_l3, target_bbox_px=target_bbox_px
        )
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
