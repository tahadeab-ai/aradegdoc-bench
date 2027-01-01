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

## Version Selection Guide

On `test_paired`, **OE (Over-Extraction)** counts predictions where the model should leave a field empty, while **FA (False Abstention)** counts fields left empty despite a readable value.

| Model revision | KV-F1 ↑ | Overall OE ↓ | When to use it |
| --- | ---: | ---: | --- |
| [v2.0.1](https://huggingface.co/tahadhiab/aradegdoc-vlm/tree/v2.0.1) | **0.8871** | **0.0141** | Choose for the highest KV-F1 and lowest over-extraction on the synthetic benchmark. |
| [v2.1.0](https://huggingface.co/tahadhiab/aradegdoc-vlm/tree/v2.1.0-synth-thermal-ablation) | 0.8727 | 0.0316 | Use as an ablation to isolate thermal receipt training before L3 calibration. |
| [v2.1.1](https://huggingface.co/tahadhiab/aradegdoc-vlm/tree/v2.1.1) | 0.8726 | 0.0255 | Choose for thermal POS receipts. L3 calibration reduces illegible-field OE from 0.1304 to 0.0580 versus v2.1.0, though Overall OE remains higher than v2.0.1. |

## Executive Summary (v2.1.1)

- **Official `v2.1.1` (`calibrated-thermal`) promotion** (`tahadhiab/aradegdoc-vlm` `main` & tag `v2.1.1`; previous `v2.0.1` permanently preserved under `revision="v2.0.1"`): Adds synthetic thermal POS transfer (`train_thermal_pos`, 500 samples) + L3 abstention calibration while retaining `0.0000` numeral script errors and `17.1x` lower hallucination than base `Qwen3.5-2B` (`0.4359 -> 0.0255`).
- **Significant zero-shot `CORU` transfer (`n=50`)**: **`+0.0278` paired bootstrap ΔKV-F1 (`p=0.0140`)** over `v2.0.1`, recovering schema validity from `0.8400 -> 0.9800` and halving `NumErr` (`0.0500 -> 0.0250`).
- **L3 Abstention Calibration verified**: Cuts `test_paired` **Illegible OE** from `0.1304` (`v2.1.0-synth-thermal`) to **`0.0580`** (clearing the `<= 0.08` gate). Transparent note: `Overall OE` is `0.0255` vs the `0.0200` gate — still `17.1x` lower than Base (`0.4359`).
- **Strong `v2.0.1` baseline preserved**: `+0.4567 KV-F1 over base Qwen3.5-2B` on `test_paired` (`0.4304 -> 0.8871`, 95% CI `[0.8726, 0.9028]`), `30.9x` lower hallucination as measured by v2.0.1 Overall OE versus base Qwen3.5-2B (`0.4359 -> 0.0141`), and `0.9688 KV-F1` (`0.0000` OE) on 100 `LedgerLens` invoices.

<p align="center">
  <img src="paper/figures/v2_1_1_ablation_trajectory.png" alt="3-Way Thermal POS and L3 Abstention Calibration Ablation" width="49%" />
  <img src="paper/figures/v2_1_1_benchmark_overview.png" alt="Cross-Benchmark Performance and Hallucination Reduction" width="49%" />
</p>

### 3-Way Ablation (`v2.0.1` -> `v2.1.0-synth-thermal` -> `v2.1.1-calibrated-thermal`)

| Model / Revision | `test_paired` KV-F1 | `Overall OE` | `Illegible OE` (gate ≤0.08) | `test_paired` FA | `CORU` Schema Validity | `CORU` NumErr | `CORU` FA | `CORU` Paired Bootstrap ΔKV-F1 vs `v2.0.1` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.0.1` (`revision="v2.0.1"`) | **0.8871** | **0.0141** | **0.0145** | 0.0129 | 0.8400 | 0.0500 | 0.1920 | Baseline |
| `v2.1.0-synth-thermal` (`ablation`) | 0.8727 | 0.0316 | 0.1304 | **0.0115** | **1.0000** | **0.0208** | **0.0640** | `+0.0261` (`p=0.0250`) |
| **`v2.1.1` (`main` default)** | 0.8726 | 0.0255* | **0.0580** | **0.0115** | 0.9800 | 0.0250 | 0.1360 | **`+0.0278` (`p=0.0140`)** |

*\*Transparent gate note: `v2.1.1` `Overall OE` (`0.0255`) sits slightly above the `0.0200` strict synthetic gate, yet remains **17.1× lower** than `Qwen3.5-2B Base` (`0.4359`) and cuts `Illegible OE` by more than half vs `v2.1.0` (`0.1304 -> 0.0580`). `CORU` (`n=50`) contains partial ground-truth annotations (`date_iso`: 3/50, `total_raw`: 16/50), which depresses absolute F1 across all models.*

### Model Selection / Operating Point Guide

- **`v2.1.1` (`main` default — recommended for real-world & mobile):** Best for thermal POS receipts and edge/Ollama deployment (`CORU +0.0278 ΔF1, p=0.0140`, `98%` schema validity, `0.0580` Illegible OE, `0.0000` `test_paired` NumErr).
- **`v2.0.1` (`revision="v2.0.1"` — maximum synthetic abstention strictness):** Best when strict synthetic abstention is paramount (`test_paired` Overall OE `0.0141`, `KV-F1 0.8871`).

<p align="center">
  <img src="paper/figures/degradation_curves.png" alt="Paired L0-L3 Degradation Curves" width="48%" />
  <img src="paper/figures/abstention_tradeoff.png" alt="Abstention vs Over-Extraction Trade-off" width="48%" />
</p>

## Project Ecosystem

| Component | Link | Version / Notes |
| --- | --- | --- |
| **Python SDK (`PyPI`)** | https://pypi.org/project/aradockit/ | `pip install aradockit` (`v0.4.0`) |
| **SDK + Bilingual Android App** | https://github.com/tahadeab-ai/aradockit | Thin APK (`15.53 MiB`): [v0.4.0 Release](https://github.com/tahadeab-ai/aradockit/releases/tag/v0.4.0) |
| **Benchmark & Technical Report** | https://github.com/tahadeab-ai/aradegdoc-bench | [`v2.1.1` Release + PDF](https://github.com/tahadeab-ai/aradegdoc-bench/releases/tag/v2.1.1) |
| **OTA Model Registry** | https://github.com/tahadeab-ai/edge-modelops-registry | [`model-v1.0.4`](https://github.com/tahadeab-ai/edge-modelops-registry/releases/tag/model-v1.0.4) |
| **HF Model (FP16 LoRA)** | https://huggingface.co/tahadhiab/aradegdoc-vlm | `v2.1.1`, `v2.0.1` tagged |
| **HF GGUF / Ollama / Mobile LoRA** | https://huggingface.co/tahadhiab/aradegdoc-vlm-gguf | `1,407+` downloads (`v2.1.1`, `v2.0.1`) |
| **HF Dataset** | https://huggingface.co/datasets/tahadhiab/aradegdoc-bench | `3,130` samples (`v2.1.0`, `v2.0.1`) |
| **HF Live Demo Space** | https://huggingface.co/spaces/tahadhiab/aradegdoc-demo | Live ZeroGPU Gradio Space |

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

### Real-World & OOD (`test_real` — 100 External Synthetic `LedgerLens` + 50 Natural Smartphone `CORU` Receipts)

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

## Security & Reproducibility

- **Pinned Hugging Face Revisions:** Pin `revision` explicitly when calling `resolve_latest_hf_checkpoint(..., revision="<commit-sha>")` or `ResumableJSONLWriter(..., hf_revision="<commit-sha>")`, or set `ARADEGDOC_HF_REVISION` (or `HF_REVISION`) in the environment to avoid mutable `main` branch fetches.
- **Environment-Only Tokens:** Authentication tokens are read strictly from `HF_TOKEN` in the environment; never hardcode tokens in configs or scripts.
- **Checksum Verification:** Verify downloaded model weights and release artifacts with SHA-256 (`sha256sum <file>` on Linux/macOS or `Get-FileHash <file> -Algorithm SHA256` in PowerShell) before evaluation or deployment.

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

---

**Author:** Taha Dhiab (`tahadeab60@gmail.com`) · [GitHub](https://github.com/tahadeab-ai) · [Hugging Face](https://huggingface.co/tahadhiab) · [LinkedIn](https://www.linkedin.com/in/taha-dhiab)
