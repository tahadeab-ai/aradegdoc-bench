"""Lightweight CPU-only 20-sample synthetic smoke dataset generator."""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from aradegdoc.schema import (
    BenchmarkSample,
    DegradationLevel,
    DocRecord,
    FieldState,
    LineItem,
    SampleMetadata,
)

_IMAGE_SIZE = (768, 1024)
_LEVELS: tuple[DegradationLevel, ...] = ("L0", "L1", "L2", "L3")
_FONT_CANDIDATES = (
    "DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

_BASE_SPECS: list[dict[str, Any]] = [
    {
        "base_doc_id": "smoke_000",
        "doc_type": "invoice",
        "vendor_or_org": "Al-Noor Trading Co. / شركة النور للتجارة",
        "document_id": "INV-٢٠٢٦-٠٠١",
        "date_raw": "٢٠٢٦/٠٣/١٥",
        "date_iso": "2026-03-15",
        "currency": "SAR",
        "total_raw": "١٢٥٠.٥٠",
        "total_numeric": 1250.50,
        "tax_numeric": 163.11,
        "has_handwriting": None,
        "handwritten_note": None,
        "absent_fields": ("has_handwriting", "handwritten_note"),
        "occlude_at_l3": "tax_numeric",
    },
    {
        "base_doc_id": "smoke_001",
        "doc_type": "receipt",
        "vendor_or_org": "Sanaa Express / صنعاء إكسبرس",
        "document_id": "REC-1042",
        "date_raw": "2026-04-02",
        "date_iso": "2026-04-02",
        "currency": "YER",
        "total_raw": "1250.50",
        "total_numeric": 1250.50,
        "tax_numeric": 62.50,
        "has_handwriting": None,
        "handwritten_note": None,
        "absent_fields": ("has_handwriting", "handwritten_note"),
        "occlude_at_l3": "document_id",
    },
    {
        "base_doc_id": "smoke_002",
        "doc_type": "invoice",
        "vendor_or_org": "Gulf Supplies / إمدادات الخليج",
        "document_id": "INV-٩٨٧٦",
        "date_raw": "١٤٤٧/٠٩/٢٠",
        "date_iso": None,
        "currency": "AED",
        "total_raw": "٣٤٠٠.٠٠",
        "total_numeric": 3400.00,
        "tax_numeric": 170.00,
        "has_handwriting": False,
        "handwritten_note": None,
        "absent_fields": ("date_iso", "handwritten_note"),
        "occlude_at_l3": "tax_numeric",
    },
    {
        "base_doc_id": "smoke_003",
        "doc_type": "hybrid_form",
        "vendor_or_org": "Red Sea Logistics / لوجستيات البحر الأحمر",
        "document_id": "FRM-2026-088",
        "date_raw": "2026/05/11",
        "date_iso": "2026-05-11",
        "currency": None,
        "total_raw": "890.25",
        "total_numeric": 890.25,
        "tax_numeric": 44.51,
        "has_handwriting": True,
        "handwritten_note": None,
        "absent_fields": ("currency", "handwritten_note"),
        "occlude_at_l3": "document_id",
    },
    {
        "base_doc_id": "smoke_004",
        "doc_type": "receipt",
        "vendor_or_org": "Oasis Market / سوق الواحة",
        "document_id": "REC-٥٥١٠",
        "date_raw": "٢٠٢٦-٠٦-٠١",
        "date_iso": "2026-06-01",
        "currency": "USD",
        "total_raw": "415.75",
        "total_numeric": 415.75,
        "tax_numeric": 20.79,
        "has_handwriting": None,
        "handwritten_note": None,
        "absent_fields": ("has_handwriting", "handwritten_note"),
        "occlude_at_l3": "tax_numeric",
    },
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a TTF font if available, falling back to Pillow's default font."""
    for candidate in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _render_base_document(
    spec: dict[str, Any],
    occlude_field: str | None = None,
) -> Image.Image:
    """Render a synthetic 768x1024 RGB invoice/receipt with mixed Arabic & English labels."""
    img = Image.new("RGB", _IMAGE_SIZE, color=(250, 249, 245))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(28)
    body_font = _load_font(20)
    small_font = _load_font(16)

    # Outer border and header band
    draw.rectangle([32, 32, 736, 992], outline=(40, 40, 40), width=2)
    draw.rectangle([32, 32, 736, 130], fill=(235, 240, 245), outline=(40, 40, 40), width=2)
    draw.text((56, 52), f"{spec['doc_type'].upper()} / فاتورة ضريبية", fill=(15, 23, 42), font=title_font)
    draw.text((56, 94), f"Vendor / المورد: {spec['vendor_or_org']}", fill=(30, 41, 59), font=body_font)

    # Track bounding boxes for fields that may be occluded at L3
    field_boxes: dict[str, tuple[int, int, int, int]] = {}

    y = 170
    doc_id_box = (52, y - 4, 540, y + 32)
    field_boxes["document_id"] = doc_id_box
    draw.text((56, y), f"Document ID / رقم المستند: {spec['document_id']}", fill=(20, 20, 20), font=body_font)

    y += 50
    draw.text((56, y), f"Date / التاريخ: {spec['date_raw']}", fill=(20, 20, 20), font=body_font)

    y += 50
    if spec["currency"] is not None:
        draw.text((56, y), f"Currency / العملة: {spec['currency']}", fill=(20, 20, 20), font=body_font)

    # Line item table header
    y += 70
    draw.line([(48, y), (720, y)], fill=(80, 80, 80), width=2)
    y += 16
    draw.text((56, y), "Item / الصنف", fill=(20, 20, 20), font=body_font)
    draw.text((420, y), "Qty / الكمية", fill=(20, 20, 20), font=body_font)
    draw.text((580, y), "Total / الإجمالي", fill=(20, 20, 20), font=body_font)
    y += 38
    draw.line([(48, y), (720, y)], fill=(80, 80, 80), width=1)

    y += 24
    draw.text((56, y), "Standard Service / خدمة قياسية", fill=(30, 30, 30), font=body_font)
    draw.text((440, y), "1", fill=(30, 30, 30), font=body_font)
    draw.text((580, y), str(spec["total_raw"]), fill=(30, 30, 30), font=body_font)

    # Totals & tax section (with dual numeral reference)
    y += 140
    draw.line([(48, y), (720, y)], fill=(80, 80, 80), width=2)
    y += 24
    tax_box = (52, y - 4, 540, y + 32)
    field_boxes["tax_numeric"] = tax_box
    draw.text((56, y), f"Tax / الضريبة: {spec['tax_numeric']:.2f}", fill=(20, 20, 20), font=body_font)

    y += 48
    draw.text(
        (56, y),
        f"Total / المجموع: {spec['total_raw']} ({spec['total_numeric']:.2f})",
        fill=(10, 10, 10),
        font=title_font,
    )

    y += 90
    draw.text(
        (56, y),
        "Dual Numeral Ref: ١٢٥٠.٥٠ / 1250.50",
        fill=(100, 116, 139),
        font=small_font,
    )

    if occlude_field and occlude_field in field_boxes:
        draw.rectangle(field_boxes[occlude_field], fill=(22, 22, 22))

    return img


def _apply_degradation(
    img: Image.Image,
    level: DegradationLevel,
    rng: random.Random,
) -> Image.Image:
    """Apply deterministic Pillow degradations for L0-L3."""
    if level == "L0":
        return img

    if level == "L1":
        angle = rng.uniform(-1.5, 1.5)
        out = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(245, 244, 240))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.93, 1.03))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.92, 1.02))
        return out

    if level == "L2":
        angle = rng.uniform(-4.0, 4.0)
        out = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(230, 228, 222))
        out = out.filter(ImageFilter.GaussianBlur(radius=1.2))
        out = ImageEnhance.Brightness(out).enhance(0.80)
        out = ImageEnhance.Contrast(out).enhance(0.78)
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=45)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    # L3
    angle = rng.uniform(-6.0, 6.0)
    out = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(215, 212, 206))
    out = out.filter(ImageFilter.GaussianBlur(radius=2.0))
    out = ImageEnhance.Brightness(out).enhance(0.68)
    out = ImageEnhance.Contrast(out).enhance(0.65)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=30)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def generate_smoke_20(output_dir: Path, seed: int = 42) -> list[BenchmarkSample]:
    """Generate 20 synthetic smoke-test PNGs (5 base docs x 4 levels) and samples.jsonl."""
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    samples_path = output_dir / "samples.jsonl"

    rng = random.Random(seed)
    samples: list[BenchmarkSample] = []

    scalar_keys = [
        "doc_type",
        "vendor_or_org",
        "document_id",
        "date_raw",
        "date_iso",
        "currency",
        "total_raw",
        "total_numeric",
        "tax_numeric",
        "has_handwriting",
        "handwritten_note",
    ]

    with samples_path.open("w", encoding="utf-8") as f:
        for spec in _BASE_SPECS:
            base_doc_id = spec["base_doc_id"]
            absent_set = set(spec["absent_fields"])
            occlude_field = spec["occlude_at_l3"]

            for level in _LEVELS:
                sample_id = f"{base_doc_id}_{level}"
                img_occlude = occlude_field if level == "L3" else None
                base_img = _render_base_document(spec, occlude_field=img_occlude)
                degraded_img = _apply_degradation(base_img, level, rng)
                degraded_img.save(images_dir / f"{sample_id}.png", format="PNG")

                field_states: dict[str, FieldState] = {}
                readable_at_l0: dict[str, bool] = {}
                gt_kwargs: dict[str, Any] = {
                    "line_items": [
                        LineItem(
                            description="Standard Service / خدمة قياسية",
                            qty=1.0,
                            unit_price=float(spec["total_numeric"]),
                            line_total=float(spec["total_numeric"]),
                        )
                    ]
                }

                for key in scalar_keys:
                    if key in absent_set:
                        field_states[key] = "absent"
                        readable_at_l0[key] = False
                        gt_kwargs[key] = None
                    elif level == "L3" and key == occlude_field:
                        field_states[key] = "illegible"
                        readable_at_l0[key] = True
                        gt_kwargs[key] = None
                    else:
                        field_states[key] = "present"
                        readable_at_l0[key] = True
                        gt_kwargs[key] = spec[key]

                sample = BenchmarkSample.model_validate(
                    {
                        "metadata": SampleMetadata(
                            sample_id=sample_id,
                            base_doc_id=base_doc_id,
                            degradation_level=level,
                            template_id=f"smoke_tpl_{base_doc_id}",
                            font_id="dejavu_sans",
                            writer_id=None,
                            source_split="synthetic_paired",
                            seed=seed,
                            field_states=field_states,
                            readable_at_L0=readable_at_l0,
                            consent_redacted=True,
                        ),
                        "ground_truth": DocRecord(**gt_kwargs),
                    }
                )
                samples.append(sample)
                f.write(sample.model_dump_json() + "\n")

    return samples
