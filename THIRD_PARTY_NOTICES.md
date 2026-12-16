# Third-Party Notices

This project incorporates or references the following third-party datasets, models, and open-source Arabic fonts.

## Datasets

### 1. LedgerLens (External Synthetic)
- **Classification:** **External Synthetic** (Chromium/Playwright-rendered bilingual ZATCA-style invoices).
- **License:** Apache-2.0.
- **Usage in AraDegDoc-Bench:** 100 samples in `test_real` (`OOD` external synthetic evaluation).

### 2. CORU (`abdoelsayed/CORU`)
- **Classification:** **Natural Smartphone Receipts** (real-world Egyptian/Arabic smartphone-captured receipts).
- **Pinned Commit SHA:** `b032b74f26346da8c4c090d37079b51adbadcb6d`
- **License Metadata Discrepancy:** Upstream `abdoelsayed/CORU` lists `MIT` in its repository `README.md` and `CC-BY-4.0` in its Hugging Face dataset card YAML metadata.
- **Usage in AraDegDoc-Bench:** 50 samples in `test_real` for pure Synthetic-to-Real zero-shot evaluation. AraDegDoc-Bench v2.1.0 does **not** redistribute additional `CORU` training images.

## Open-Source Arabic Fonts (Thermal POS Simulator)

| Font Family | License |
|---|---|
| `Noto Naskh Arabic` | SIL Open Font License 1.1 (`OFL-1.1`) |
| `Amiri` | SIL Open Font License 1.1 (`OFL-1.1`) |
| `Noto Sans Arabic` | SIL Open Font License 1.1 (`OFL-1.1`) |
| `Cairo` | SIL Open Font License 1.1 (`OFL-1.1`) |
| `Tajawal` | SIL Open Font License 1.1 (`OFL-1.1`) |
| `IBM Plex Sans Arabic` | SIL Open Font License 1.1 (`OFL-1.1`) |
| `Noto Kufi Arabic` | SIL Open Font License 1.1 (`OFL-1.1`) |
| `Scheherazade New` | SIL Open Font License 1.1 (`OFL-1.1`) |
| `Readex Pro` | SIL Open Font License 1.1 (`OFL-1.1`) |
| `Almarai` | SIL Open Font License 1.1 (`OFL-1.1`) |
