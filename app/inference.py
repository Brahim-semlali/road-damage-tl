"""Model logic of the demo app: find the trained runs, load them on CPU, predict and explain.

A run folder (downloaded from Drive into ``models/``) contains ``config.json``, ``best.pt`` and
``predictions.npz`` (for the class names). Preprocessing and Grad-CAM layers come from ``src/``
so the app sees exactly what the evaluation saw.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn

from src.compare import MODEL_ORDER
from src.data.transforms import eval_transforms
from src.explain.gradcam import road_focus, target_layers, vit_reshape
from src.models.factory import create_model

RUN_DIR = Path("models")


@dataclass
class LoadedModel:
    model: str
    strategy: str
    net: nn.Module
    classes: list[str]
    image_size: int


@dataclass
class Prediction:
    label: str
    probs: dict[str, float]
    overlay: np.ndarray      # 224x224x3 uint8: Grad-CAM over the resized image
    ms: float                # forward pass time (CPU), without Grad-CAM
    road_focus: float | None = None   # share of the Grad-CAM heat in the lower half of the image


def discover_runs(root: Path = RUN_DIR) -> dict[str, Path]:
    """Newest complete run (by timestamp, whatever the strategy) for each model, in the order of the paper."""
    found: dict[str, Path] = {}
    if not Path(root).is_dir():
        return found
    runs = [r for r in Path(root).iterdir() if len(r.name.split("__")) == 3
            and all((r / f).exists() for f in ("best.pt", "config.json", "predictions.npz"))]
    for run in sorted(runs, key=lambda r: r.name.split("__")[2]):     # yyyymmdd-hhmmss sorts chronologically
        found[run.name.split("__")[0]] = run
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    return dict(sorted(found.items(), key=lambda kv: order.get(kv[0], 99)))


def best_model(names: list[str], results_csv: Path) -> str:
    """Installed model with the best test macro F1 in ``results_csv`` (first installed one if unknown)."""
    from src.compare import MODEL_NAMES
    try:
        g = pd.read_csv(results_csv)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return names[0]
    key = {v: k for k, v in MODEL_NAMES.items()}
    for display in g.sort_values("F1-score", ascending=False).Model:
        if key.get(display) in names:
            return key[display]
    return names[0]


def load_run(run: Path) -> LoadedModel:
    cfg = json.loads((run / "config.json").read_text())
    classes = [str(c) for c in np.load(run / "predictions.npz", allow_pickle=True)["classes"]]
    net = create_model(cfg["model"], len(classes), pretrained=False, timm_name=cfg.get("timm_name"))
    net.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    return LoadedModel(cfg["model"], cfg["strategy"], net.eval(), classes,
                       int(cfg.get("data", {}).get("image_size", 224)))


def to_rgb(img: Image.Image) -> np.ndarray:
    """RGB uint8 array, rotated as the photo is displayed (EXIF orientation of phone pictures)."""
    return np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)


def predict(m: LoadedModel, rgb: np.ndarray, with_cam: bool = True) -> Prediction:
    x = eval_transforms(m.image_size)(image=rgb)["image"].unsqueeze(0)
    m.net.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        logits = m.net(x)
        ms = (time.perf_counter() - t0) * 1000
    probs = logits.softmax(1)[0].tolist()
    idx = int(np.argmax(probs))

    focus = None
    shown = cv2.resize(rgb, (m.image_size, m.image_size)).astype(np.float32) / 255.0
    if with_cam:
        reshape = vit_reshape(m.net) if m.model == "vit_b16" else None
        with GradCAM(model=m.net, target_layers=target_layers(m.net, m.model),
                     reshape_transform=reshape) as cam:
            heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(idx)])[0]
        overlay = show_cam_on_image(shown, heat, use_rgb=True)
        focus = road_focus(heat)
        m.net.zero_grad(set_to_none=True)    # Grad-CAM's backward pass leaves gradients (~1 GB for 5 models)
        m.net.eval()
    else:
        overlay = (shown * 255).astype(np.uint8)
    return Prediction(m.classes[idx], dict(zip(m.classes, probs)), overlay, ms, focus)
