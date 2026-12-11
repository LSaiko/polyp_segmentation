# CLAUDE.md

U-Net polyp segmentation pipeline (PyTorch) with a FastAPI serving layer. Experiments so far are CPU runs of `LightUNet` on a small synthetic Kvasir-SEG-style dataset (see `COMPARISON.md`); no real-data results exist in the repo.

## Layout
- `model.py` - `LightUNet` (from scratch) and `build_model()` (smp ResNet34 option)
- `dataset.py` - `PolypDataset`, Albumentations transforms, `create_dataloaders`
- `losses.py` - `DiceLoss`, `BCEDiceLoss`, `dice_score`, `iou_score`
- `train_light.py` - training loop (hyperparameters in its CONFIG)
- `visualize.py` - prediction grids and curves; `export_model.py` - checkpoint to `model.pt`/ONNX
- `main.py` - FastAPI (`/health`, `/predict`); `Dockerfile`; `.github/workflows/docker.yml` builds/pushes image to GHCR on push to main

## Commands
`pip install -r requirements.txt`, `python train_light.py`, `python visualize.py`, `python export_model.py`.

## Notes
- No automated tests exist; CI only builds the Docker image.
- `data/`, `checkpoints/`, `logs/` are not tracked.
- Keep docs consistent: `comparison_report.png` header shows Run 2 min val loss 0.4661, whereas docs say 0.1718.
- Branch + PR; do not push to main.
