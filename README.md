# AraDegDoc-Bench

[![Source license: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-315D91?style=flat-square)](LICENSE)
[![Latest stable release](https://img.shields.io/github/v/release/tahadeab-ai/aradegdoc-bench?style=flat-square)](https://github.com/tahadeab-ai/aradegdoc-bench/releases/latest)
[![Benchmark CI status](https://github.com/tahadeab-ai/aradegdoc-bench/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tahadeab-ai/aradegdoc-bench/actions/workflows/ci.yml)
[![Technical report build status](https://github.com/tahadeab-ai/aradegdoc-bench/actions/workflows/build-paper.yml/badge.svg?branch=main)](https://github.com/tahadeab-ai/aradegdoc-bench/actions/workflows/build-paper.yml)

[![Hugging Face dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-FFCA28?style=flat-square&logo=huggingface&logoColor=212529)](https://huggingface.co/datasets/tahadhiab/aradegdoc-bench)
[![Hugging Face model](https://img.shields.io/badge/Hugging%20Face-Model-FFCA28?style=flat-square&logo=huggingface&logoColor=212529)](https://huggingface.co/tahadhiab/aradegdoc-vlm)
[![Hugging Face demo Space](https://img.shields.io/badge/Hugging%20Face-Demo%20Space-FFCA28?style=flat-square&logo=huggingface&logoColor=212529)](https://huggingface.co/spaces/tahadhiab/aradegdoc-demo)
[![Frozen evaluation engine](https://img.shields.io/badge/Evaluation-Frozen%20engine-4C5B77?style=flat-square)](https://github.com/tahadeab-ai/aradegdoc-bench/releases/tag/v0.1.0-eval-freeze)

**AraDegDoc-Bench** is an abstention-calibrated paired degradation benchmark (`L0`–`L3`) and fine-tuned 2B Vision-Language Model (`tahadhiab/aradegdoc-vlm`) for Arabic and bilingual (Arabic/English) structured JSON document extraction. It isolates visual degradation effects from layout complexity, enforces strict Pydantic v2 nullability with 3-state field ground truth (`present | absent | illegible`), preserves Eastern Arabic-Indic (`٠-٩`) vs. Western (`0-9`) numeral scripts, and evaluates all models under a frozen scoring engine (`v0.1.0-eval-freeze`) with `base_doc_id` Cluster Bootstrap 95% confidence intervals.

## Executive Summary (v2.0.0)

- **+0.4567 KV-F1 over base `Qwen3.5-2B`** on `test_paired` (`0.4304 -> 0.8871`, 95% CI `[0.8726, 0.9028]`), and `+0.3327` over `numind/NuExtract3` (`0.5544`) at less than half the VRAM (`5.006 GB` vs `10.888 GB`).
- **30.9x lower over-extraction** on null fields (`0.4359 -> 0.0141` overall; `0.0000` on `L0`–`L2`) with `0.0129` false abstention and `1.0000` JSON parse & schema validity.
- **Zero numeral script errors** (`0.2142 -> 0.0000`), preserving verbatim `٠-٩` vs `0-9` digits.
- **Strong Real-Domain Transfer (`test_real`, `n=150`)**: Reaches **0.9688 KV-F1** (`0.0000` over-extraction, `0.0000` false abstention) on 100 `LedgerLens` invoices, and improves zero-shot OOD extraction on 50 real `CORU` smartphone receipts (`0.1983 -> 0.2430` KV-F1, ahead of `NuExtract3` at `0.2141`).

<p align="center">
  <img src="paper/figures/degradation_curves.png" alt="Paired L0-L3 Degradation Curves" width="48%" />
  <img src="paper/figures/abstention_tradeoff.png" alt="Abstention vs Over-Extraction Trade-off" width="48%" />
</p>

## Project Ecosystem

| Component | Link | Visibility |
| --- | --- | --- |
| Code & Frozen Eval | https://github.com/tahadeab-ai/aradegdoc-bench | Public |
| Technical Report PDF | https://github.com/tahadeab-ai/aradegdoc-bench/releases/download/v2.0.1/aradegdoc_technical_report.pdf | Public (`v2.0.1`) |
| Benchmark Dataset | https://huggingface.co/datasets/tahadhiab/aradegdoc-bench | Public |
| Fine-Tuned Model (`2B`) | https://huggingface.co/tahadhiab/aradegdoc-vlm | Public |
| Live Interactive Demo | https://huggingface.co/spaces/tahadhiab/aradegdoc-demo | Public |
| Evaluation Logs & Runs | https://huggingface.co/datasets/tahadhiab/aradegdoc-runs | Private |

## Benchmark Results

<!-- BENCHMARK_TABLE_START -->
| Run | Split | KV-F1 | Over-Ext (Overall) | False Abstention | Numeral Script Err |
| --- | --- | --- | --- | --- | --- |
| tahadhiab/aradegdoc-vlm | test_paired | 0.8871 | 0.0141 | 0.0129 | 0.0000 |
| tahadhiab/aradegdoc-vlm | test_paired_L2_L3 | 0.8175 | 0.0188 | 0.0323 | 0.0000 |
| numind/NuExtract3 | test_paired | 0.5544 | 0.4051 | 0.0450 | 0.0678 |
| Qwen/Qwen3.5-2B | test_paired | 0.4304 | 0.4359 | 0.1382 | 0.2142 |
| Qwen/Qwen3-VL-4B-Instruct | test_paired | 0.2835 | 0.2513 | 0.1773 | 0.2037 |
| pytesseract-ara+eng | test_paired | 0.3003 | 0.0000 | 0.7264 | 0.0000 |
| Qwen/Qwen3.5-2B | smoke_20 | 0.5879 | 0.3333 | 0.1029 | 0.0000 |
| Qwen/Qwen3-VL-4B-Instruct | smoke_20 | 0.6126 | 0.0889 | 0.1200 | 0.1111 |
<!-- BENCHMARK_TABLE_END -->

### Real-World & OOD (`test_real` — 100 `LedgerLens` + 50 `CORU` Receipts)

| Model | LedgerLens KV-F1 (n=100) | LedgerLens OE | CORU KV-F1 (n=50) | CORU OE |
| --- | --- | --- | --- | --- |
| `tahadhiab/aradegdoc-vlm` (`v2.0.0`) | **0.9688** [0.9500, 0.9838] | **0.0000** | 0.2430 [0.2014, 0.2850] | 0.4753 |
| `numind/NuExtract3` | 0.6756 [0.6667, 0.6844] | 0.6667 | 0.2141 [0.1860, 0.2411] | 0.6965 |
| `Qwen/Qwen3.5-2B` | 0.5760 [0.5563, 0.5931] | 0.6333 | 0.1983 [0.1636, 0.2311] | 0.5929 |
| `Qwen/Qwen3-VL-4B-Instruct` | 0.5595 [0.5422, 0.5760] | 0.6533 | **0.2467** [0.2120, 0.2812] | 0.5576 |
| `pytesseract-ara+eng` | 0.3298 [0.3178, 0.3409] | 0.1433 | 0.0833 [0.0301, 0.1376] | **0.0729** |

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

## Local Deployment (GGUF / llama.cpp / Ollama)

Quantized GGUF weights and the multimodal vision projector (`mmproj`) for **AraDegDoc-VLM-2B v2.0.1** are published at [`tahadhiab/aradegdoc-vlm-gguf`](https://huggingface.co/tahadhiab/aradegdoc-vlm-gguf):

| File | Size | Purpose |
|---|---|---|
| `aradegdoc-vlm-2b-Q4_K_M.gguf` | 1225.67 MB (1.197 GiB) | 4-bit quantized language model (recommended) |
| `aradegdoc-vlm-2b-Q8_0.gguf` | 1918.81 MB (1.874 GiB) | 8-bit quantized language model |
| `mmproj-aradegdoc-vlm-2b-f16.gguf` | 637.27 MB (0.622 GiB) | FP16 vision projector (required for image input) |

```bash
# llama.cpp multimodal CLI
llama-mtmd-cli -m aradegdoc-vlm-2b-Q4_K_M.gguf --mmproj mmproj-aradegdoc-vlm-2b-f16.gguf --image doc.png -p "Extract the document fields..." -n 256 --temp 0

# Ollama (place GGUFs and Modelfile in the same directory)
ollama create aradegdoc-vlm -f Modelfile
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

Code, documentation, and synthetic benchmark assets are released under the [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)). In `test_real`, the `LedgerLens` subset is Apache-2.0 and the `CORU` smartphone receipt subset remains MIT. Verify external base model (`Qwen3.5-2B`) license terms separately before commercial redistribution.
