"""Lightweight Kaggle CPU PaddleOCR baseline script for AraDegDoc-Bench."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse_receipt_text(text: str) -> dict[str, object]:
    """Deterministic regex/heuristic field parser matching the pytesseract baseline."""
    total_match = re.search(r"(?:TOTAL|الاجمالي|الإجمالي|المجموع)\s*[:\-]?\s*([0-9٠-٩.,]+)", text, re.IGNORECASE)
    date_match = re.search(r"(\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4})", text)
    currency = None
    for code in ("SAR", "YER", "AED", "USD"):
        if re.search(rf"\b{code}\b", text, re.IGNORECASE):
            currency = code
            break
    return {
        "document_type": "receipt",
        "document_id": None,
        "date_raw": date_match.group(1) if date_match else None,
        "date_iso": None,
        "vendor_name": None,
        "total_raw": total_match.group(1) if total_match else None,
        "total_num": None,
        "currency": currency,
        "tax_num": None,
        "is_handwritten": False,
        "has_stamp": False,
        "line_items": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images_dir", type=Path, help="Directory of PNG images")
    parser.add_argument("out_jsonl", type=Path, help="Output predictions JSONL")
    args = parser.parse_args()

    from paddleocr import PaddleOCR  # lazy import for Kaggle CPU

    ocr = PaddleOCR(use_angle_cls=True, lang="ar", show_log=False)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as out:
        for img_path in sorted(args.images_dir.glob("*.png")):
            result = ocr.ocr(str(img_path), cls=True)
            lines = [line[1][0] for block in (result or []) if block for line in block]
            pred = parse_receipt_text("\n".join(lines))
            row = {"sample_id": img_path.stem, "prediction": json.dumps(pred, ensure_ascii=False)}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
