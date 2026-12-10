# Contributing to AraDegDoc-Bench

Thank you for your interest in contributing to **AraDegDoc-Bench**!

## Frozen Evaluation Policy

- `src/aradegdoc/eval/` is **frozen at `v0.1.0-eval-freeze`** to preserve comparability across all benchmark runs.
- Pull requests modifying `src/aradegdoc/eval/` will not be accepted unless explicitly scoped to a new major benchmark version.

## Development Workflow

1. Fork the repository and create a feature branch from `main` (e.g., `feat/my-change` or `fix/my-bug`).
2. Install development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
3. Make minimal, well-tested changes. Do not commit files larger than **5 MB**, raw PDF binaries, or any API tokens (`hf_`, `ghp_`).
4. Run all local checks before opening a PR:
   ```bash
   ruff check .
   pytest -v
   python -m aradegdoc.report --check
   ```
5. Open a Pull Request against `main` and ensure all GitHub Actions checks (`verify` and `build-paper` when `paper/**` is touched) pass.
