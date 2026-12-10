# AraDegDoc-Bench

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![CI verify](https://github.com/tahadeab-ai/aradegdoc-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/tahadeab-ai/aradegdoc-bench/actions/workflows/ci.yml)
[![Build Technical Report PDF](https://github.com/tahadeab-ai/aradegdoc-bench/actions/workflows/build-paper.yml/badge.svg)](https://github.com/tahadeab-ai/aradegdoc-bench/actions/workflows/build-paper.yml)
[![Release v1.1.0](https://img.shields.io/badge/Release-v1.1.0-orange.svg)](https://github.com/tahadeab-ai/aradegdoc-bench/releases/tag/v1.1.0)
[![Frozen Eval](https://img.shields.io/badge/Eval%20Engine-v0.1.0--eval--freeze-brightgreen.svg)](https://github.com/tahadeab-ai/aradegdoc-bench/releases/tag/v0.1.0-eval-freeze)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-aradegdoc--bench-yellow.svg)](https://huggingface.co/datasets/tahadhiab/aradegdoc-bench)
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-aradegdoc--vlm-yellow.svg)](https://huggingface.co/tahadhiab/aradegdoc-vlm)
[![HF Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Live%20Demo-blue.svg)](https://huggingface.co/spaces/tahadhiab/aradegdoc-demo)

**AraDegDoc-Bench** is an abstention-calibrated paired degradation benchmark (`L0`–`L3`) and fine-tuned 2B Vision-Language Model (`tahadhiab/aradegdoc-vlm`) for Arabic and bilingual (Arabic/English) structured JSON document extraction. It isolates visual degradation effects from layout complexity, enforces strict Pydantic v2 nullability with 3-state field ground truth (`present | absent | illegible`), preserves Eastern Arabic-Indic (`٠-٩`) vs. Western (`0-9`) numeral scripts, and evaluates all models under a frozen scoring engine (`v0.1.0-eval-freeze`) with `base_doc_id` Cluster Bootstrap 95% confidence intervals.

## Executive Summary

- **+0.2447 KV-F1 over base `Qwen3.5-2B`** on `test_paired` (`0.3922 -> 0.6369`, 95% CI `[0.6106, 0.6638]`), and `+0.0939` over `numind/NuExtract3` (`0.5430`) at less than half the VRAM (`4.997 GB` vs `10.866 GB`).
- **11.3x lower over-extraction** on null fields (`0.3084 -> 0.0272` overall; `0.0000` on `illegible` occluded fields) with `0.0003` false abstention and `1.0000` JSON parse & schema validity.
- **Zero numeral script errors** (`0.1399 -> 0.0000`), preserving verbatim `٠-٩` vs `0-9` digits.
- **Inference-time Unsharp-Mask boost**: `UnsharpMask(radius=2, percent=150, threshold=3)` lifts `L2+L3` KV-F1 to `0.7049` (`L2`: `0.6312 -> 0.6911`, `L3`: `0.6815 -> 0.7213`).
- **Honest OOD Evaluation (`test_real`)**: Evaluated on 100 real-world `LedgerLens` receipts, `NuExtract3` leads at `0.6722` KV-F1 while `AraDegDoc-VLM-2B` drops to `0.2778` due to synthetic-to-real layout shift—documenting the exact gap for mixed real-synthetic training.

<p align="center">
  <img src="paper/figures/degradation_curves.png" alt="Paired L0-L3 Degradation Curves" width="48%" />
  <img src="paper/figures/abstention_tradeoff.png" alt="Abstention vs Over-Extraction Trade-off" width="48%" />
</p>

## Project Ecosystem

| Component | Link | Visibility |
| --- | --- | --- |
| Code & Frozen Eval | https://github.com/tahadeab-ai/aradegdoc-bench | Public |
| Technical Report PDF | https://github.com/tahadeab-ai/aradegdoc-bench/releases/download/v1.1.0/aradegdoc_technical_report.pdf | Public (`v1.1.0`) |
| Benchmark Dataset | https://huggingface.co/datasets/tahadhiab/aradegdoc-bench | Public |
| Fine-Tuned Model (`2B`) | https://huggingface.co/tahadhiab/aradegdoc-vlm | Public |
| Live Interactive Demo | https://huggingface.co/spaces/tahadhiab/aradegdoc-demo | Public |
| Evaluation Logs & Runs | https://huggingface.co/datasets/tahadhiab/aradegdoc-runs | Private |

## Benchmark Results

<!-- BENCHMARK_TABLE_START -->
| Run | Split | KV-F1 | Over-Ext (Overall) | False Abstention | Numeral Script Err |
| --- | --- | --- | --- | --- | --- |
| tahadhiab/aradegdoc-vlm | test_paired | 0.6369 | 0.0272 | 0.0003 | 0.0000 |
| tahadhiab/aradegdoc-vlm | test_paired_L2_L3 | 0.7049 | 0.0486 | 0.0007 | 0.0000 |
| numind/NuExtract3 | test_paired | 0.5430 | 0.2680 | 0.2352 | 0.0000 |
| Qwen/Qwen3.5-2B | test_paired | 0.3922 | 0.3084 | 0.2080 | 0.1399 |
| Qwen/Qwen3-VL-4B-Instruct | test_paired | 0.3842 | 0.2390 | 0.1933 | 0.0252 |
| pytesseract-ara+eng | test_paired | 0.2210 | 0.0009 | 0.5572 | 0.0000 |
| Qwen/Qwen3.5-2B | smoke_20 | 0.5879 | 0.3333 | 0.1029 | 0.0000 |
| Qwen/Qwen3-VL-4B-Instruct | smoke_20 | 0.6126 | 0.0889 | 0.1200 | 0.1111 |
<!-- BENCHMARK_TABLE_END -->

### Out-of-Distribution (`test_real` — 100 `LedgerLens` Receipts)

| Model | KV-F1 [95% CI] | Over-Ext (Overall) | False Abstention | Numeral Script Err | Schema Valid |
| --- | --- | --- | --- | --- | --- |
| `numind/NuExtract3` | **0.6722** [0.6622, 0.6811] | 0.6667 | **0.0000** | **0.0000** | **1.0000** |
| `Qwen/Qwen3.5-2B` | 0.5657 [0.5471, 0.5831] | 0.6333 | 0.0500 | 0.0842 | 0.9500 |
| `Qwen/Qwen3-VL-4B-Instruct` | 0.5521 [0.5334, 0.5698] | 0.6467 | 0.1550 | 0.0103 | 0.9700 |
| `pytesseract-ara+eng` | 0.3307 [0.3187, 0.3416] | **0.1333** | 0.6288 | **0.0000** | **1.0000** |
| `tahadhiab/aradegdoc-vlm` | 0.2778 [0.2518, 0.3060] | 0.9500 | 0.1963 | 0.0211 | 0.9500 |

## Documentation

- [Architecture Guide](docs/ARCHITECTURE.md) — Schema design, Union-Find zero-leakage splits, degradation pipeline, and frozen scorer internals.
- [Reproducibility Guide](docs/REPRODUCIBILITY.md) — Exact Kaggle `T4 x2` commands, LoRA hyperparameters, Unsharp-Mask ablation, and seeds.
- [Contributing Guide](CONTRIBUTING.md) — Branch/PR workflow, frozen `eval/` policy, and CI checks.
- [Portfolio Snippets](docs/PORTFOLIO_SNIPPETS.md) — Verified CV bullets, SOP paragraph, and showcase summary.

## Quickstart

### 1. Install, Lint, Test & Verify Report

```bash
pip install -e ".[dev]"
ruff check .
pytest -v
python -m aradegdoc.report --check
```

### 2. Inference with `tahadhiab/aradegdoc-vlm`

```python
import torch
from PIL import Image, ImageFilter
from transformers import AutoProcessor, AutoModelForImageTextToText
from aradegdoc.prompts import build_extraction_prompt

model_id = "tahadhiab/aradegdoc-vlm"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, torch_dtype=torch.float16, device_map="auto"
)

image = Image.open("receipt.png").convert("RGB")
# Optional for blurry/degraded (L2/L3) inputs:
# image = image.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))

messages = [
    {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": build_extraction_prompt()}]}
]
inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### 3. Score Local JSONL Predictions

Run `python -m aradegdoc.eval samples.jsonl predictions.jsonl` on UTF-8 files (one [`BenchmarkSample`](src/aradegdoc/schema.py) per line in `samples.jsonl`, and `{"sample_id": ..., "prediction": ...}` per line in `predictions.jsonl`). To exercise the full scoring path locally on CPU:

```bash
python - <<'PY'
import json
from pathlib import Path
from aradegdoc.synth.smoke_20 import generate_smoke_20

output = Path("smoke-local")
samples = generate_smoke_20(output, seed=42)
with (output / "predictions.jsonl").open("w", encoding="utf-8") as predictions:
    for sample in samples:
        row = {
            "sample_id": sample.metadata.sample_id,
            "prediction": sample.ground_truth.model_dump_json(),
        }
        predictions.write(json.dumps(row, ensure_ascii=False) + "\n")
PY
python -m aradegdoc.eval smoke-local/samples.jsonl smoke-local/predictions.jsonl
```

## Citation

```bibtex
@misc{dhiab2026aradegdoc,
  title  = {AraDegDoc-Bench: Abstention-Calibrated Structured JSON Extraction for Degraded Bilingual Arabic Documents},
  author = {Dhiab, Taha Mohammed Mohammed Saleh},
  year   = {2026},
  url    = {https://github.com/tahadeab-ai/aradegdoc-bench}
}
```

## License

Code and documentation are released under the [MIT License](LICENSE). Verify external dataset (`LedgerLens`) and base model (`Qwen3.5-2B`) license terms separately before commercial redistribution.
