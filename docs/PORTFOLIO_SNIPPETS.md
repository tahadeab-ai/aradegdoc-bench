# Portfolio Snippets (Verified Metrics Only)

Author: Taha Mohammed Mohammed Saleh Dhiab (`tahadeab60@gmail.com`)
All metrics below are directly sourced from `artifacts/*_summary.json`.

## Industry 1-Page CV (3 Bullets)

- **AraDegDoc-Bench & AraDegDoc-VLM-2B** — Built a 2,300-sample paired degradation benchmark (`L0`–`L3`) and fine-tuned `Qwen3.5-2B` (16-bit FP16 LoRA, 5.0 GB VRAM) for Arabic/bilingual JSON extraction, lifting `test_paired` KV-F1 from `0.3922` to `0.6369` (`0.7049` on `L2+L3` with `UnsharpMask`) and outperforming `NuExtract3` (`0.5430`) at half the VRAM.
- **Abstention Calibration & Script Fidelity** — Cut over-extraction on absent/occluded fields by `11.3x` (`0.3084 -> 0.0272`, `0.0000` on `illegible` fields), reduced false abstention to `0.0003`, eliminated Eastern Arabic-Indic vs. Western numeral script errors (`0.1399 -> 0.0000`), and achieved `1.0000` schema validity.
- **Production-Grade Reproducibility & Open Release** — Engineered Union-Find zero-leakage splits, a frozen `v0.1.0` evaluation engine with Cluster Bootstrap 95% CIs, CI-verified reporting, and public GitHub (`v1.1.0`), Hugging Face Dataset/Model/Space releases, and a LaTeX technical report.

## Academic 2-Page CV (4 Bullets)

- **AraDegDoc-Bench: Paired Degradation & 3-State Abstention Benchmark** (`2026`) — Designed a 2,300-sample Arabic/bilingual document extraction benchmark (`train=1,468`, `val=368`, `test_paired=364`, `test_real=100`) with 3-state field annotations (`present | absent | illegible`), paired `L0`–`L3` degradations with targeted `L3` occluders, and Union-Find connected-component splitting across `base_doc_id`, `template_id`, and `vendor_or_org`.
- **Frozen Anti-Gaming Evaluation Engine (`v0.1.0-eval-freeze`)** — Implemented ExtractBench-compatible symmetric null scoring, separate `absent` vs. `illegible` over-extraction tracking, strict no-digit-normalization numeral script error scoring, and 1,000-replicate `base_doc_id` Cluster Bootstrap 95% confidence intervals.
- **Calibrated 2B VLM & Inference-Time Ablation** — Fine-tuned `Qwen3.5-2B` (FP16 LoRA, `r=16, alpha=32`) to `0.6369` KV-F1 (`[0.6106, 0.6638]`), `11.3x` lower over-extraction (`0.0272`), `0.0003` false abstention, and `0.0000` numeral script error; demonstrated `+5.99` (`L2`) / `+3.98` (`L3`) KV-F1 gains (`0.7049` combined) via `UnsharpMask` preprocessing.
- **Honest OOD Generalization Analysis & Open Artifacts** — Benchmarked 5 models on 100 real-world `LedgerLens` receipts (`test_real`), diagnosing synthetic-to-real schema shift (`NuExtract3` `0.6722` vs. `AraDegDoc-VLM-2B` `0.2778`); published code, frozen scorer, technical report PDF, HF dataset/model, and live demo Space ([GitHub](https://github.com/tahadeab-ai/aradegdoc-bench) | [HF](https://huggingface.co/tahadhiab)).

## Master's Statement of Purpose (SOP) Paragraph

To study how multimodal models fail under real-world visual noise and compliance bias, I designed and released **AraDegDoc-Bench**, an abstention-calibrated benchmark and fine-tuned 2B Vision-Language Model for degraded Arabic and bilingual structured JSON extraction. Rather than conflating layout complexity with capture noise, I built a paired `L0`–`L3` degradation pipeline with 3-state field ground truth (`present | absent | illegible`), Union-Find zero-leakage splitting, and a frozen evaluation engine with Cluster Bootstrap confidence intervals. Fine-tuning `Qwen3.5-2B` via FP16 LoRA (`4.997 GB` VRAM) raised `test_paired` KV-F1 from `0.3922` to `0.6369` (`0.7049` on `L2+L3` with `UnsharpMask`), cut over-extraction `11.3x` (`0.3084 -> 0.0272`), and eliminated numeral script errors (`0.0000`). Equally important, evaluating out-of-distribution on 100 real `LedgerLens` receipts revealed a sharp synthetic-to-real gap (`0.2778` vs. `NuExtract3`'s `0.6722`), motivating my graduate research into domain-robust abstention and multilingual multimodal grounding.

## LinkedIn Showcase Post

Excited to release **AraDegDoc-Bench v1.1.0** — an open-source, abstention-calibrated benchmark and 2B VLM for structured JSON extraction on degraded Arabic & bilingual documents!

Why this matters:
When invoices or receipts are blurry or occluded, VLMs often suffer from *compliance bias*—hallucinating plausible values instead of returning `null`, or silently altering Eastern Arabic-Indic (`٠-٩`) digits.

Key verified results on `test_paired` (`n=364`, 95% Cluster Bootstrap CIs):
- `AraDegDoc-VLM-2B` (FP16 LoRA, 5.0 GB VRAM): **0.6369 KV-F1** (up from `0.3922` on base `Qwen3.5-2B`, and ahead of `NuExtract3` at `0.5430`)
- **11.3x lower over-extraction** (`0.3084 -> 0.0272`, `0.0000` on `illegible` occluded fields)
- **0.0000 numeral script error** (`0.1399 -> 0.0000`) & **1.0000 schema validity**
- **0.7049 KV-F1** on `L2+L3` with lightweight `UnsharpMask` preprocessing

We also include an honest OOD evaluation on 100 real `LedgerLens` receipts (`test_real`), where `NuExtract3` leads at `0.6722` KV-F1 and our synthetic-trained 2B model drops to `0.2778`—highlighting why mixed real-synthetic training matters.

Explore everything (MIT licensed):
- GitHub & Technical Report PDF (`v1.1.0`): https://github.com/tahadeab-ai/aradegdoc-bench
- HF Dataset: https://huggingface.co/datasets/tahadhiab/aradegdoc-bench
- HF Model: https://huggingface.co/tahadhiab/aradegdoc-vlm
- Live Demo Space: https://huggingface.co/spaces/tahadhiab/aradegdoc-demo

#ArabicNLP #DocumentAI #VisionLanguageModels #OpenSource #Benchmarking #HuggingFace
