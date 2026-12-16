"""Generate 24-image visual audit HTML and 6 representative PNGs."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from aradegdoc.synth.thermal.pipeline import generate_thermal_receipt


def main() -> None:
    samples_dir = Path("reports/preflight_samples")
    samples_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("01_80mm_203dpi_path1_noaa.png", {"seed": 101, "paper_width_mm": 80, "printer_dpi": 203, "binarization_path": 1, "camera_capture": False}),
        ("02_80mm_203dpi_path2_varT.png", {"seed": 102, "paper_width_mm": 80, "printer_dpi": 203, "binarization_path": 2, "threshold_t": 145, "camera_capture": False}),
        ("03_58mm_bakery_camera.png", {"seed": 103, "template_name": "pos_bakery_58mm.html", "paper_width_mm": 58, "printer_dpi": 203, "camera_capture": True}),
        ("04_80mm_egp_other_camera.png", {"seed": 104, "paper_width_mm": 80, "printer_dpi": 203, "currency_mode": "other", "camera_capture": True}),
        ("05_80mm_L3_occluded.png", {"seed": 105, "paper_width_mm": 80, "printer_dpi": 203, "occlude_l3": True, "camera_capture": True}),
    ]

    cards: list[str] = []
    for fname, kwargs in specs:
        res = generate_thermal_receipt(**kwargs)
        out_path = samples_dir / fname
        res.image.save(out_path)
        if fname == "01_80mm_203dpi_path1_noaa.png":
            w, h = res.image.size
            crop = res.image.crop((0, 0, min(w, 320), min(h, 240)))
            crop.save(samples_dir / "06_203dpi_closeup_crop.png")

    # 24-image HTML audit
    for i in range(24):
        res = generate_thermal_receipt(seed=200 + i, occlude_l3=(i % 6 == 5))
        buf = io.BytesIO()
        res.image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        p = res.provenance
        cards.append(
            f"<div style='border:1px solid #ccc;padding:8px;margin:8px;display:inline-block;vertical-align:top;width:280px'>"
            f"<div><b>#{i+1}</b> {p['template_name']} ({p['paper_width_mm']}mm@{p['printer_dpi']}dpi, path={p['binarization_path']})</div>"
            f"<div>currency={res.ground_truth.currency}</div>"
            f"<img src='data:image/png;base64,{b64}' style='max-width:100%'/></div>"
        )

    html = "<html><body><h1>AraDegDoc-Bench v2.1.0-preflight Visual Audit (24 Samples)</h1>" + "".join(cards) + "</body></html>"
    Path("reports/v2.1.0_preflight_visual_audit.html").write_text(html, encoding="utf-8")
    print("Generated 24-image visual audit and 6 representative PNGs.")


if __name__ == "__main__":
    main()
