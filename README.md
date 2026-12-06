# AraDegDoc-Bench

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![CI verify](https://github.com/tahadeab-ai/aradegdoc-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/tahadeab-ai/aradegdoc-bench/actions/workflows/ci.yml)
[![Frozen Eval](https://img.shields.io/badge/Eval%20Engine-v0.1.0--eval--freeze-brightgreen.svg)](https://github.com/tahadeab-ai/aradegdoc-bench/releases/tag/v0.1.0-eval-freeze)

**AraDegDoc-Bench** is a paired degradation benchmark (`L0`–`L3`) for Arabic and bilingual (Arabic/English) structured document extraction that isolates visual degradation effects from layout complexity. It evaluates schema-valid JSON extraction, exact numeral script preservation (`٠-٩` vs `0-9`), and calibrated `null` abstention on absent and occluded/illegible fields under a frozen evaluation engine (`v0.1.0-eval-freeze`).

## Project Ecosystem

| Component | Repository | Status |
| --- | --- | --- |
| Code & Frozen Eval | https://github.com/tahadeab-ai/aradegdoc-bench | Public |
| Benchmark Dataset | https://huggingface.co/datasets/tahadhiab/aradegdoc-bench | *Private during development* |
| Fine-Tuned Model & Checkpoints | https://huggingface.co/tahadhiab/aradegdoc-vlm | *Private during development* |
| Evaluation Logs & Artifacts | https://huggingface.co/datasets/tahadhiab/aradegdoc-runs | *Private during development* |

## Benchmark Results

<!-- BENCHMARK_TABLE_START -->
| Run | Split | KV-F1 | Over-Ext (Overall) | False Abstention | Numeral Script Err |
| --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3.5-2B | smoke_20 | 0.5879 | 0.3333 | 0.1029 | 0.0000 |
| Qwen/Qwen3-VL-4B-Instruct | smoke_20 | 0.6126 | 0.0889 | 0.1200 | 0.1111 |
<!-- BENCHMARK_TABLE_END -->

## Reproducible Quickstart

```bash
pip install -e ".[dev]"
make lint
make test
make check-report
```
