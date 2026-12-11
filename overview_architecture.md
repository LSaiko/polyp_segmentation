# Architecture overview

## High level
Colonoscopy image in, binary polyp mask out (semantic segmentation). Train offline, export weights, serve via FastAPI in Docker.

## Mid level
    data/kvasir-seg (images, masks)
        -> dataset.py   (PolypDataset, augmentation, train/val split)
        -> train_light.py (LightUNet from model.py, BCEDiceLoss from losses.py,
                           ReduceLROnPlateau, best checkpoint saved)
        -> visualize.py (prediction grids, training curves -> PNGs)
        -> export_model.py (checkpoint -> model.pt / ONNX)
        -> main.py (FastAPI: GET /health, POST /predict -> mask PNG) in Dockerfile
    .github/workflows/docker.yml: build & push image to GHCR on push to main

## Low level
- `model.py`: `DoubleConv`, `EncoderBlock`, `DecoderBlock` (skip connections), `LightUNet`; `build_model(use_lightweight)` can return an smp ResNet34 U-Net.
- `losses.py`: `DiceLoss`, `BCEDiceLoss(bce_weight, dice_weight)`; metrics `dice_score`, `iou_score`, `pixel_accuracy`.
- `dataset.py`: train/val transforms with Albumentations; val split is the last 20% of sorted filenames.
- Experiments: `run1_config.md`, `run2_config.md`, `COMPARISON.md`; figures `run*_prediction_grid.png`, `run*_training_curves.png`, `comparison_report.png`.
