# Road-only input (remove the source bias) — design

**Status:** approved 2026-11-29 (short design, approach A).

## Why
Each class of the dataset comes from a different image source (sky, framing, resolution). On a real
photo of a damaged highway (big blue sky, dashcam-like view), ViT-B/16 and AlexNet predicted **Good**
with their Grad-CAM on the sky; cropping the lower part of the same photo made the 5 models predict
**Very poor** (65–95 %). The models must decide from the road surface only.

## Goals
- Every image seen by a model (training, test, demo app) shows only the road region.
- Measure the effect: macro F1 "full image" vs "road only" on the same fixed test set (size of the bias).
- Usable immediately in the app with the existing models; retrained models plugged in when available.

Non-goals: pixel-perfect damage segmentation; retraining all 13 configurations now (3 first).
Anti-goal: a mask that removes the damage itself (potholes are not labelled "road" by Cityscapes models).

## Approaches considered
- **A. Road segmentation + filled road region (chosen).** SegFormer-B0 (Cityscapes) finds road pixels;
  the convex hull of these pixels is kept (so potholes inside the road stay visible), the rest is gray,
  the image is cropped to the region. Fallback when < 10 % road is found (close-ups): bottom half.
- B. Fixed bottom-half crop: simple, but keeps roadside/buildings and cuts distant road. Used as fallback.
- C. Attention loss on Grad-CAM: elegant but complex and slow on a T4; not now.

## Design
- `src/data/road_mask.py`: `RoadSegmenter` (lazy SegFormer `nvidia/segformer-b0-finetuned-cityscapes-512-1024`,
  class 0 = road), pure functions `road_region(road_map, min_road=0.10)` and `apply_region(rgb, region)`
  (gray 128 outside, crop to bounding box), and `road_only(rgb, segmenter) -> RoadView`.
- `src/data/make_road_images.py`: run once on Colab; writes `data/road/<same relative path>` for the 2,066
  images listed in `data/splits/all.csv` + `road_stats.csv` (road fraction, fallback). Resumable.
  `src.train` is unchanged: `--data-root <road dir> --out runs_road`.
- `src/road_summary.py`: table full vs road-only (best F1 per configuration) → `results/road/full_vs_road.md`.
- Notebook `04_road_only_colab.ipynb`: preprocessing (archive cached on Drive), training of scratch CNN,
  AlexNet partial FT, ViT-B/16 full FT into `runs_road/`, comparison into `results/road/`.
- App: sidebar checkbox **Road only** (default on). The road view is shown next to the photo; models are
  taken from `models_road/` when present, otherwise the full-image models are used on the road view
  (with a caption saying so).
- Dependency: `transformers`.

## Known limits (to report)
Car hood / wipers at the bottom of some images stay visible; the shape of the road region still differs
between sources; ~0.4 s per image on CPU for the segmentation.
