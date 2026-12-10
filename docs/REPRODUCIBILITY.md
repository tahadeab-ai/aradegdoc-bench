# Reproducibility Guide

All experiments in **AraDegDoc-Bench** were executed reproducibly using deterministic seeds, pinned configurations in `configs/`, and Kaggle CPU/GPU (`T4 x2`, 16 GB VRAM per GPU) environments.

## 1. Environment Setup

```bash
git clone https://github.com/tahadeab-ai/aradegdoc-bench.git
cd aradegdoc-bench
pip install -e ".[dev]"
```

## 2. Dataset Build (Kaggle CPU)

- **Config**: `configs/build_dataset/`
- **Seed**: `42`
- **Splits**: `train=1,468` (367 clusters), `val=368` (92 clusters), `test_paired=364` (91 clusters), `test_real=100` (`LedgerLens` OOD, 100 clusters).
- **Published Dataset**: [`tahadhiab/aradegdoc-bench`](https://huggingface.co/datasets/tahadhiab/aradegdoc-bench)

## 3. Zero-Shot Baselines (Kaggle GPU `T4 x2` / CPU)

Configs are stored under `configs/baselines/`:
- `pytesseract-ara+eng`: CPU OCR + regex extractor (`1.37 tok/s`, `0.000 GB` VRAM).
- `Qwen/Qwen3.5-2B` (FP16): `5.361 GB` peak VRAM, `16.55 tok/s`.
- `Qwen/Qwen3-VL-4B-Instruct` (4-bit NF4): `5.470 GB` peak VRAM, `8.84 tok/s`.
- `numind/NuExtract3` (FP16): `10.866 GB` peak VRAM, `11.46 tok/s`.

All baseline summaries and 1,000-replicate Cluster Bootstrap CIs are committed in `artifacts/baseline_*_summary.json`.

## 4. Fine-Tuning `AraDegDoc-VLM-2B` (Single-GPU T4)

- **Config**: `configs/train/`
- **Base Model**: `Qwen/Qwen3.5-2B` (16-bit FP16, `load_in_4bit=False`)
- **Hardware**: Single NVIDIA T4 GPU (`CUDA_VISIBLE_DEVICES="0"`), peak VRAM `4.997 GB`.
- **LoRA Hyperparameters**: `r=16`, `lora_alpha=32`, `warmup_steps=20`, `3` epochs (`552` optimizer steps).
- **Published Weights**: [`tahadhiab/aradegdoc-vlm`](https://huggingface.co/tahadhiab/aradegdoc-vlm)

## 5. Unsharp-Mask Inference Ablation (`L2+L3`)

- **Config**: `configs/ablation/`
- **Preprocessing**: `PIL.ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3)` applied at inference time on `test_paired` `L2` and `L3` splits (`n=182`, 91 clusters).
- **Result**: `0.7049` KV-F1 (`L2`: `0.6911`, `L3`: `0.7213`), committed in `artifacts/aradegdoc_vlm_2b_unsharp_summary.json`.

## 6. Local Verification

```bash
ruff check .
pytest -v
python -m aradegdoc.report --check
```
