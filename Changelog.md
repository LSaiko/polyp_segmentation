# Changelog

## 2026-12-11
- Fixed number discrepancies: Run 2 min val loss 0.1718 -> 0.4661 (matches curves/PNG; not comparable to Run 1 due to different loss weights); LightUNet size ~7.7M/~500K -> 7,763,041 params. `comparison_report.png` delta tile noted as stale (not regenerated).
- README: embedded existing figures with captions; added Docker workflow badge.
- Added `CLAUDE.md`, `Changelog.md`, `overview_architecture.md`.
- No test suite exists, so no pytest CI was added.

## Earlier
- Run 1 (baseline) and Run 2 (tuned) experiments, comparison report, FastAPI serving layer, Docker image workflow (see git history).
