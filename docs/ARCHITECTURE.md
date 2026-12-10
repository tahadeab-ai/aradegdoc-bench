# AraDegDoc-Bench Architecture

## System Overview

```mermaid
flowchart LR
    S["synth/generator.py<br/>Synthetic Docs (Arabic/Bilingual)"] --> D["degrade/pipeline.py<br/>Paired L0-L3 + L3 Occluders"]
    D --> SP["synth/splits.py<br/>Union-Find Zero-Leakage Splits"]
    SP --> DS["HF Dataset<br/>train=1468, val=368, test_paired=364"]
    R["LedgerLens OOD<br/>test_real=100"] --> EV
    DS --> TR["Qwen3.5-2B FP16 LoRA<br/>tahadhiab/aradegdoc-vlm"]
    TR --> EV["eval/ (FROZEN v0.1.0)<br/>Symmetric Null + Bootstrap CI"]
    EV --> RP["report.py & plots.py<br/>README Table & Figures"]
```

## Module Guide

| Module | Responsibility |
| --- | --- |
| [`src/aradegdoc/schema.py`](../src/aradegdoc/schema.py) | Strict Pydantic v2 `DocRecord`, `LineItem`, `SampleMetadata`, and `BenchmarkSample`. Enforces `extra="forbid"`, 3-state `FieldState` (`present \| absent \| illegible`), and a model validator guaranteeing `absent`/`illegible` fields map to `None` in `ground_truth`. |
| [`src/aradegdoc/eval/`](../src/aradegdoc/eval/) | **Frozen (`v0.1.0-eval-freeze`)**. Implements `normalization.py` (whitespace/punctuation normalization with strict no-digit-normalization), `metrics.py` (ExtractBench-compatible symmetric null scoring, `over_extraction_rate_absent/illegible/overall`, `false_abstention_rate`, `numeral_script_error_rate`), `bootstrap.py` (1,000-replicate `base_doc_id` Cluster Bootstrap 95% CIs), and `__main__.py` CLI. |
| [`src/aradegdoc/synth/generator.py`](../src/aradegdoc/synth/generator.py) | Deterministic synthetic Arabic and bilingual invoice/receipt/hybrid-form renderer with non-PII entities (`consent_redacted=True`). |
| [`src/aradegdoc/synth/splits.py`](../src/aradegdoc/synth/splits.py) | Union-Find (`_DisjointSet`) connected-component splitter over `base_doc_id`, `template_id`, and non-null `vendor_or_org` to guarantee zero cross-split leakage. |
| [`src/aradegdoc/degrade/pipeline.py`](../src/aradegdoc/degrade/pipeline.py) | Paired `L0`–`L3` degradation pipeline (blur, JPEG compression, skew, illumination, and targeted `L3` bounding-box occluders that transition readable fields to `illegible`). |
| [`src/aradegdoc/checkpointing.py`](../src/aradegdoc/checkpointing.py) | Resumable JSONL prediction checkpointing and Hugging Face Hub artifact sync for Kaggle GPU sessions. |
| [`src/aradegdoc/prompts.py`](../src/aradegdoc/prompts.py) | Canonical schema-aware extraction prompt enforcing verbatim numeral script preservation and explicit `null` abstention. |
| [`src/aradegdoc/report.py`](../src/aradegdoc/report.py) | Reads `artifacts/*_summary.json` and updates/verifies the `README.md` benchmark table (`--check` in CI). |
| [`src/aradegdoc/plots.py`](../src/aradegdoc/plots.py) | Generates publication-ready figures in `paper/figures/` directly from `artifacts/*_summary.json`. |

## Data-Leakage Prevention Guarantees

1. **Schema Separation**: `DocRecord` (the model generation target) strictly excludes `degradation_level`, `sample_id`, `field_states`, and `occluder_bboxes`.
2. **Connected-Component Splitting**: `assign_disjoint_splits` ensures that no `base_doc_id`, `template_id`, or `vendor_or_org` appears in more than one split (`train`, `val`, `test_paired`).
3. **Frozen Scorer**: `src/aradegdoc/eval/` is frozen at `v0.1.0-eval-freeze` and verified in every PR.
