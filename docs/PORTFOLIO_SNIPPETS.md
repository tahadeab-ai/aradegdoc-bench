# Portfolio Snippets (Verified Metrics Only — v2.0.0)

Author: Taha Mohammed Mohammed Saleh Dhiab (`tahadeab60@gmail.com`)  
All metrics below are directly sourced from `artifacts/*_summary.json` (`v2.0.0`).

## Industry 1-Page CV (3 Bullets)

- **AraDegDoc-Bench & AraDegDoc-VLM-2B (v2.0.0)** — Built a 2,630-sample paired degradation benchmark (`L0`–`L3`) rendered with Pango+HarfBuzz Arabic RTL shaping and fine-tuned `Qwen3.5-2B` (16-bit FP16 LoRA, 5.0 GB VRAM) on a 1,748-sample mixed synthetic+real corpus, lifting `test_paired` KV-F1 from `0.4304` to `0.8871` and outperforming `NuExtract3` (`0.5544`) at half the VRAM.
- **Abstention Calibration & Real-World Transfer** — Cut over-extraction on absent/occluded fields by `30.9x` (`0.4359 -> 0.0141`, `0.0000` on `L0`–`L2`), reduced false abstention to `0.0129`, eliminated Eastern Arabic-Indic vs. Western numeral script errors (`0.2142 -> 0.0000`), and achieved `0.9688` KV-F1 (`0.0000` over-extraction) on 100 `LedgerLens` invoices and `0.2430` zero-shot KV-F1 on 50 real `CORU` smartphone receipts.
- **Production-Grade Reproducibility & Open Release** — Engineered Union-Find zero-leakage splits, a frozen `v0.1.0` evaluation engine with Cluster Bootstrap 95% CIs, CI-verified reporting, and public GitHub (`v2.0.0`), Hugging Face Dataset/Model/Space releases, and a LaTeX technical report.

## Academic 2-Page CV (4 Bullets)

- **AraDegDoc-Bench v2.0.0: Paired Degradation & 3-State Abstention Benchmark** (`2026`) — Designed a 2,630-sample Arabic/bilingual document extraction benchmark (`train=1,468`, `val=368`, `test_paired=364`, `train_real_mix=280`, `test_real=150`) with Pango+HarfBuzz RTL rendering, 3-state field annotations (`present | absent | illegible`), paired `L0`–`L3` degradations, and Union-Find connected-component splitting.
- **Frozen Anti-Gaming Evaluation Engine (`v0.1.0-eval-freeze`)** — Implemented ExtractBench-compatible symmetric null scoring, separate `absent` vs. `illegible` over-extraction tracking, strict no-digit-normalization numeral script error scoring, and 1,000-replicate `base_doc_id` Cluster Bootstrap 95% confidence intervals.
- **Calibrated 2B VLM & Mixed Synthetic+Real LoRA** — Fine-tuned `Qwen3.5-2B` (FP16 LoRA, `r=16, alpha=32`) to `0.8871` KV-F1 (`[0.8726, 0.9028]`), `30.9x` lower over-extraction (`0.0141`), `0.0129` false abstention, and `0.0000` numeral script error (`L0=0.9427`, `L1=0.9441`, `L2=0.9148`, `L3=0.7120`).
- **Two-Tier Real-Domain Evaluation (`LedgerLens` & `CORU`)** — Benchmarked 5 models on 100 external synthetic `LedgerLens` invoices (`0.9688` KV-F1, `0.0000` OE) and 50 completely unseen natural smartphone `CORU` receipts (`0.2430` KV-F1 vs. `0.1983` base `Qwen3.5-2B`, pure Synthetic-to-Real); schema defines 11 scalar fields + `line_items` (12 keys total; KV-F1 evaluates the 11 scalar fields); published code, frozen scorer, technical report PDF, HF dataset/model, and live demo Space ([GitHub](https://github.com/tahadeab-ai/aradegdoc-bench) | [HF](https://huggingface.co/tahadhiab)).

## Master's Statement of Purpose (SOP) Paragraph

To study how multimodal models fail under real-world visual noise and compliance bias, I designed and released **AraDegDoc-Bench v2.0.0**, an abstention-calibrated benchmark and fine-tuned 2B Vision-Language Model for degraded Arabic and bilingual structured JSON extraction. Rather than conflating layout complexity with capture noise, I built a Pango+HarfBuzz RTL paired `L0`–`L3` degradation pipeline with 3-state field ground truth (`present | absent | illegible`), Union-Find zero-leakage splitting, and a frozen evaluation engine with Cluster Bootstrap confidence intervals. Fine-tuning `Qwen3.5-2B` via FP16 LoRA (`5.006 GB` VRAM) on a mixed synthetic+real corpus raised `test_paired` KV-F1 from `0.4304` to `0.8871`, cut over-extraction `30.9x` (`0.4359 -> 0.0141`), and eliminated numeral script errors (`0.0000`), while reaching `0.9688` KV-F1 on 100 `LedgerLens` invoices and improving zero-shot extraction on 50 unseen `CORU` smartphone receipts (`0.1983 -> 0.2430`).

## LinkedIn Showcase Post

Excited to release **AraDegDoc-Bench v2.0.0** — an open-source, abstention-calibrated benchmark and 2B VLM for structured JSON extraction on degraded Arabic & bilingual documents!

Key verified `v2.0.0` results (`n=364` `test_paired`, 95% Cluster Bootstrap CIs):
- `AraDegDoc-VLM-2B` (FP16 LoRA, 5.0 GB VRAM): **0.8871 KV-F1** (up from `0.4304` on base `Qwen3.5-2B`, and ahead of `NuExtract3` at `0.5544`)
- **30.9x lower over-extraction** (`0.4359 -> 0.0141`, `0.0000` on `L0`–`L2`)
- **0.0000 numeral script error** (`0.2142 -> 0.0000`) & **1.0000 schema validity**
- **0.9688 KV-F1** (`0.0000` over-extraction) on 100 `LedgerLens` invoices, and `0.2430` zero-shot KV-F1 on 50 unseen `CORU` smartphone receipts

Explore everything (Apache-2.0 licensed):
- GitHub & Technical Report PDF (`v2.0.0`): https://github.com/tahadeab-ai/aradegdoc-bench
- HF Dataset: https://huggingface.co/datasets/tahadhiab/aradegdoc-bench
- HF Model: https://huggingface.co/tahadhiab/aradegdoc-vlm
- Live Demo Space: https://huggingface.co/spaces/tahadhiab/aradegdoc-demo
