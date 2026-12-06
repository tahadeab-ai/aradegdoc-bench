"""Modular Arabic/bilingual synthetic document generator with WeasyPrint + Pillow fallback."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from aradegdoc.degrade.pipeline import degrade_document
from aradegdoc.schema import (
    BenchmarkSample,
    CurrencyCode,
    DegradationLevel,
    DocRecord,
    DocType,
    FieldState,
    LineItem,
    SampleMetadata,
)

_IMAGE_SIZE = (768, 1024)
_EASTERN_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

TEMPLATE_SPECS: dict[str, dict[str, Any]] = {
    "inv_zatca_ar_en": {
        "doc_type": "invoice",
        "font_id": "dejavu_sans",
        "header_bg": (232, 240, 248),
        "accent": (20, 60, 110),
        "title_ar": "فاتورة ضريبية مبسطة",
        "title_en": "Tax Invoice",
    },
    "inv_modern_rtl": {
        "doc_type": "invoice",
        "font_id": "dejavu_sans",
        "header_bg": (238, 245, 236),
        "accent": (24, 92, 58),
        "title_ar": "فاتورة مبيعات",
        "title_en": "Commercial Invoice",
    },
    "rec_thermal_compact": {
        "doc_type": "receipt",
        "font_id": "dejavu_sans_mono",
        "header_bg": (244, 244, 242),
        "accent": (45, 45, 45),
        "title_ar": "إيصال استلام نقدي",
        "title_en": "Cash Receipt",
    },
    "rec_retail_bilingual": {
        "doc_type": "receipt",
        "font_id": "dejavu_sans",
        "header_bg": (248, 240, 234),
        "accent": (128, 56, 20),
        "title_ar": "سند قبض",
        "title_en": "Retail Receipt",
    },
    "form_admin_hybrid": {
        "doc_type": "hybrid_form",
        "font_id": "dejavu_sans",
        "header_bg": (236, 238, 246),
        "accent": (55, 48, 120),
        "title_ar": "نموذج طلب إداري",
        "title_en": "Administrative Form",
    },
    "form_clinic_intake": {
        "doc_type": "hybrid_form",
        "font_id": "dejavu_sans",
        "header_bg": (234, 246, 246),
        "accent": (15, 100, 108),
        "title_ar": "استمارة مراجعة عيادة",
        "title_en": "Clinic Intake Form",
    },
}

# Disjoint vendor pools per template_id (12+ distinct Arabic/bilingual vendors)
VENDOR_POOLS: dict[str, list[str]] = {
    "inv_zatca_ar_en": [
        "شركة النور للتجارة / Al-Noor Trading Co.",
        "مؤسسة الفجر للمقاولات / Al-Fajr Contracting Est.",
    ],
    "inv_modern_rtl": [
        "إمدادات الخليج الحديثة / Gulf Modern Supplies",
        "مجموعة الرؤية التجارية / Vision Commercial Group",
    ],
    "rec_thermal_compact": [
        "أسواق الواحة المركزية / Oasis Central Markets",
        "مخبز وأفران السعادة / Al-Saada Bakery",
    ],
    "rec_retail_bilingual": [
        "متجر التقنية الذكية / Smart Tech Store",
        "دار الكتاب العربي / Arab Book House",
    ],
    "form_admin_hybrid": [
        "لوجستيات البحر الأحمر / Red Sea Logistics",
        "مكتب الخدمات الموحدة / Unified Services Bureau",
    ],
    "form_clinic_intake": [
        "عيادة الشفاء التخصصية / Al-Shifa Specialty Clinic",
        "مركز الرعاية الطبية / Medical Care Center",
    ],
}

FONT_MANIFEST: list[dict[str, str]] = [
    {
        "font_id": "dejavu_sans",
        "family": "DejaVu Sans",
        "license": "Bitstream Vera / Public Domain",
        "fallback": "Pillow default bitmap/TTF",
    },
    {
        "font_id": "dejavu_sans_mono",
        "family": "DejaVu Sans Mono",
        "license": "Bitstream Vera / Public Domain",
        "fallback": "Pillow default bitmap/TTF",
    },
]

_FONT_CANDIDATES = (
    "DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

_ITEM_CATALOG: list[tuple[str, float]] = [
    ("استشارة تقنية / Technical Consulting", 450.00),
    ("توريد مستلزمات مكتبية / Office Supplies", 180.50),
    ("خدمة صيانة دورية / Maintenance Service", 320.00),
    ("شحن وتوصيل سريع / Express Delivery", 75.25),
    ("رسوم فحص ومراجعة / Inspection Fee", 210.00),
]

_HANDWRITTEN_NOTES: list[str] = [
    "تم الاستلام نقداً",
    "يرجى المراجعة قبل الاعتماد",
    "مدفوع بالكامل - شكراً",
]


def write_font_manifest(output_dir: Path) -> Path:
    """Write font_manifest.json into output_dir and return its path."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "font_manifest.json"
    manifest_path.write_text(
        json.dumps({"fonts": FONT_MANIFEST}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _to_eastern(text: str) -> str:
    return text.translate(_EASTERN_DIGITS)


def _try_weasyprint_render(html_str: str) -> Image.Image | None:
    """Render HTML via WeasyPrint if installed and Pango/Cairo libs are functional."""
    try:
        import weasyprint  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        doc = weasyprint.HTML(string=html_str).render()
        if hasattr(doc, "write_png"):
            import io

            png_bytes = doc.write_png()
            return Image.open(io.BytesIO(png_bytes)).convert("RGB").resize(_IMAGE_SIZE)
    except (OSError, RuntimeError, AttributeError):
        return None
    return None


def _build_html_document(
    tpl_spec: dict[str, Any],
    gt: DocRecord,
    field_states: dict[str, FieldState],
) -> str:
    """Build RTL HTML5/CSS Grid document for WeasyPrint rendering."""
    rows_html = "\n".join(
        f"<tr><td>{it.description}</td><td>{it.qty}</td><td>{it.line_total}</td></tr>"
        for it in gt.line_items
    )
    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head><meta charset="utf-8"><style>
body {{ font-family: 'DejaVu Sans', sans-serif; width: 768px; height: 1024px; margin: 0; padding: 32px; background: #faf9f5; }}
.header {{ padding: 16px; border: 2px solid #222; margin-bottom: 20px; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
th, td {{ border-bottom: 1px solid #888; padding: 8px; text-align: right; }}
</style></head>
<body>
  <div class="header">
    <h1>{tpl_spec['title_ar']} / {tpl_spec['title_en']}</h1>
    <p>{gt.vendor_or_org or ''}</p>
  </div>
  <div class="grid">
    <div>Document ID: {gt.document_id or ''}</div>
    <div>Date: {gt.date_raw or ''}</div>
    <div>Currency: {gt.currency or ''}</div>
    <div>Tax: {gt.tax_numeric if field_states.get('tax_numeric') == 'present' else ''}</div>
  </div>
  <table><tr><th>Item</th><th>Qty</th><th>Total</th></tr>{rows_html}</table>
  <h2>Total: {gt.total_raw or ''}</h2>
</body></html>"""


def _render_pillow_document(
    tpl_spec: dict[str, Any],
    gt: DocRecord,
    field_states: dict[str, FieldState],
) -> tuple[Image.Image, dict[str, tuple[int, int, int, int]]]:
    """Deterministic Pillow renderer returning (RGB image, scalar field bounding boxes)."""
    img = Image.new("RGB", _IMAGE_SIZE, color=(250, 249, 245))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(26)
    body_font = _load_font(19)
    small_font = _load_font(16)

    accent = tpl_spec["accent"]
    header_bg = tpl_spec["header_bg"]
    bboxes: dict[str, tuple[int, int, int, int]] = {}

    draw.rectangle([28, 28, 740, 996], outline=accent, width=2)
    draw.rectangle([28, 28, 740, 140], fill=header_bg, outline=accent, width=2)
    draw.text((52, 46), f"{tpl_spec['title_ar']}  |  {tpl_spec['title_en']}", fill=accent, font=title_font)
    bboxes["doc_type"] = (48, 42, 660, 38)

    if field_states["vendor_or_org"] == "present" and gt.vendor_or_org:
        draw.text((52, 92), f"Vendor / المورد: {gt.vendor_or_org}", fill=(25, 25, 25), font=body_font)
        bboxes["vendor_or_org"] = (48, 88, 660, 32)

    y = 172
    if field_states["document_id"] == "present" and gt.document_id:
        draw.text((52, y), f"Document ID / رقم المستند: {gt.document_id}", fill=(20, 20, 20), font=body_font)
        bboxes["document_id"] = (48, y - 4, 620, 32)

    y += 48
    if field_states["date_raw"] == "present" and gt.date_raw:
        draw.text((52, y), f"Date / التاريخ: {gt.date_raw}", fill=(20, 20, 20), font=body_font)
        bboxes["date_raw"] = (48, y - 4, 580, 32)
        if gt.date_iso:
            bboxes["date_iso"] = (48, y - 4, 580, 32)

    y += 48
    if field_states["currency"] == "present" and gt.currency:
        draw.text((52, y), f"Currency / العملة: {gt.currency}", fill=(20, 20, 20), font=body_font)
        bboxes["currency"] = (48, y - 4, 420, 32)

    # Line items table
    y += 64
    draw.line([(48, y), (720, y)], fill=accent, width=2)
    y += 14
    draw.text((52, y), "Description / البيان", fill=accent, font=body_font)
    draw.text((440, y), "Qty / الكمية", fill=accent, font=body_font)
    draw.text((575, y), "Amount / المبلغ", fill=accent, font=body_font)
    y += 36
    draw.line([(48, y), (720, y)], fill=(120, 120, 120), width=1)

    for item in gt.line_items:
        y += 20
        draw.text((52, y), str(item.description or ""), fill=(30, 30, 30), font=small_font)
        draw.text((455, y), f"{item.qty:g}" if item.qty is not None else "", fill=(30, 30, 30), font=small_font)
        draw.text((585, y), f"{item.line_total:.2f}" if item.line_total is not None else "", fill=(30, 30, 30), font=small_font)
        y += 26

    y = max(y + 40, 620)
    draw.line([(48, y), (720, y)], fill=accent, width=2)
    y += 22
    if field_states["tax_numeric"] == "present" and gt.tax_numeric is not None:
        draw.text((52, y), f"Tax / الضريبة: {gt.tax_numeric:.2f}", fill=(20, 20, 20), font=body_font)
        bboxes["tax_numeric"] = (48, y - 4, 520, 32)

    y += 46
    if field_states["total_raw"] == "present" and gt.total_raw:
        draw.text((52, y), f"Total / الإجمالي: {gt.total_raw}", fill=(10, 10, 10), font=title_font)
        bboxes["total_raw"] = (48, y - 4, 600, 36)
        bboxes["total_numeric"] = (48, y - 4, 600, 36)

    y += 70
    if field_states["handwritten_note"] == "present" and gt.handwritten_note:
        draw.text((52, y), f"Note / ملاحظة: {gt.handwritten_note}", fill=(35, 55, 130), font=body_font)
        bboxes["handwritten_note"] = (48, y - 4, 620, 32)

    return img, bboxes


def generate_base_document(
    base_doc_id: str,
    template_id: str,
    seed: int = 42,
    use_weasyprint: bool = False,
) -> tuple[Image.Image, BenchmarkSample, dict[str, tuple[int, int, int, int]]]:
    """Generate a single L0 base document, its BenchmarkSample, and field bounding boxes."""
    if template_id not in TEMPLATE_SPECS:
        raise ValueError(f"Unknown template_id {template_id!r}")

    rng = random.Random(seed)
    tpl_spec = TEMPLATE_SPECS[template_id]
    doc_type: DocType = tpl_spec["doc_type"]
    vendor = rng.choice(VENDOR_POOLS[template_id])

    # Choose dual-numeral vs Western digits
    use_eastern_id = rng.random() < 0.5
    raw_num = str(rng.randint(1000, 9999))
    doc_id = f"DOC-{_to_eastern(raw_num)}" if use_eastern_id else f"DOC-{raw_num}"

    # Mix Hijri-only dates (date_iso=None) and Gregorian dates
    is_hijri_only = rng.random() < 0.35
    if is_hijri_only:
        date_raw = _to_eastern(f"1447/{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}")
        date_iso: str | None = None
    else:
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        iso_str = f"2026-{month:02d}-{day:02d}"
        date_raw = _to_eastern(iso_str) if rng.random() < 0.5 else iso_str
        date_iso = iso_str

    currency: CurrencyCode = rng.choice(("SAR", "YER", "AED", "USD"))
    chosen_items = rng.sample(_ITEM_CATALOG, k=2)
    line_items = [
        LineItem(
            description=desc,
            qty=float(qty := rng.choice((1, 2, 3))),
            unit_price=price,
            line_total=round(qty * price, 2),
        )
        for desc, price in chosen_items
    ]
    subtotal = sum(it.line_total or 0.0 for it in line_items)
    tax_val = round(subtotal * 0.15, 2)
    total_val = round(subtotal + tax_val, 2)
    total_str = f"{total_val:.2f}"
    total_raw = _to_eastern(total_str) if rng.random() < 0.5 else total_str

    has_hw = rng.random() < 0.4
    hw_note: str | None = rng.choice(_HANDWRITTEN_NOTES) if has_hw else None

    # Deliberately omit 1-3 fields per base document (keeping vendor_or_org & doc_type present)
    omittable = ["currency", "tax_numeric", "handwritten_note"]
    if not has_hw:
        omittable = ["currency", "tax_numeric"]
    n_omit = rng.randint(1, min(3, len(omittable)))
    absent_fields = set(rng.sample(omittable, k=n_omit))
    if not has_hw:
        absent_fields.add("handwritten_note")
    if is_hijri_only:
        absent_fields.add("date_iso")

    raw_values: dict[str, Any] = {
        "doc_type": doc_type,
        "vendor_or_org": vendor,
        "document_id": doc_id,
        "date_raw": date_raw,
        "date_iso": date_iso,
        "currency": currency,
        "total_raw": total_raw,
        "total_numeric": total_val,
        "tax_numeric": tax_val,
        "has_handwriting": has_hw,
        "handwritten_note": hw_note,
    }

    field_states: dict[str, FieldState] = {}
    readable_at_l0: dict[str, bool] = {}
    gt_kwargs: dict[str, Any] = {"line_items": line_items}

    for k, val in raw_values.items():
        if k in absent_fields or val is None:
            field_states[k] = "absent"
            readable_at_l0[k] = False
            gt_kwargs[k] = None
        else:
            field_states[k] = "present"
            readable_at_l0[k] = True
            gt_kwargs[k] = val

    gt_record = DocRecord(**gt_kwargs)
    sample_l0 = BenchmarkSample.model_validate(
        {
            "metadata": SampleMetadata(
                sample_id=f"{base_doc_id}_L0",
                base_doc_id=base_doc_id,
                degradation_level="L0",
                template_id=template_id,
                font_id=tpl_spec["font_id"],
                writer_id=None,
                source_split="synthetic_paired",
                seed=seed,
                field_states=field_states,
                readable_at_L0=readable_at_l0,
                consent_redacted=True,
            ),
            "ground_truth": gt_record,
        }
    )

    img_pillow, bboxes = _render_pillow_document(tpl_spec, gt_record, field_states)
    if use_weasyprint:
        html_str = _build_html_document(tpl_spec, gt_record, field_states)
        wp_img = _try_weasyprint_render(html_str)
        if wp_img is not None:
            return wp_img, sample_l0, bboxes

    return img_pillow, sample_l0, bboxes


def generate_synthetic_dataset(
    output_dir: Path,
    num_base_docs: int = 12,
    levels: tuple[DegradationLevel, ...] = ("L0", "L1", "L2", "L3"),
    seed: int = 42,
    use_weasyprint: bool = False,
) -> list[BenchmarkSample]:
    """Generate paired L0-L3 synthetic dataset, font_manifest.json, and samples.jsonl."""
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    write_font_manifest(output_dir)

    template_ids = list(TEMPLATE_SPECS.keys())
    samples: list[BenchmarkSample] = []
    samples_path = output_dir / "samples.jsonl"

    with samples_path.open("w", encoding="utf-8") as f:
        for i in range(num_base_docs):
            base_doc_id = f"synth_{i:04d}"
            template_id = template_ids[i % len(template_ids)]
            doc_seed = seed + i * 100
            l0_img, sample_l0, bboxes = generate_base_document(
                base_doc_id=base_doc_id,
                template_id=template_id,
                seed=doc_seed,
                use_weasyprint=use_weasyprint,
            )

            for lvl_idx, level in enumerate(levels):
                deg_img, deg_sample = degrade_document(
                    image=l0_img,
                    sample_l0=sample_l0,
                    field_bboxes=bboxes,
                    level=level,
                    seed=doc_seed + lvl_idx,
                )
                deg_img.save(images_dir / f"{deg_sample.metadata.sample_id}.png", format="PNG")
                samples.append(deg_sample)
                f.write(deg_sample.model_dump_json() + "\n")

    return samples
