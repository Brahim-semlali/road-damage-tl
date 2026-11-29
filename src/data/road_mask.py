"""Road-only input: keep the road region of a photo, hide the rest.

Each class of the dataset comes from a different image source, so a model can classify the sky or the
framing instead of the road surface. Here a road segmenter (SegFormer-B0 trained on Cityscapes) finds
the road pixels; the filled convex hull of these pixels is kept, so potholes *inside* the road stay
visible (Cityscapes models do not label them "road"), the rest is set to gray and the image is cropped
to that region. When almost no road is found (close-up photo of a pothole), the bottom half is kept.

    view = road_only(rgb, RoadSegmenter())   # view.image is what the classifier sees
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SEGMENTER = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
ROAD_CLASS = 0          # Cityscapes "road"
MIN_ROAD = 0.10         # below this share of road pixels: fallback to the bottom half
FALLBACK_KEEP = 0.5     # share of the image (from the bottom) kept by the fallback
GRAY = 128


@dataclass
class RoadView:
    image: np.ndarray       # RGB uint8: road region, gray outside, cropped
    region: np.ndarray      # bool HxW mask on the original image
    road_fraction: float    # share of road pixels found by the segmenter
    fallback: bool          # True when the bottom half was used


def _bottom(shape: tuple[int, int]) -> np.ndarray:
    region = np.zeros(shape, bool)
    region[int(round(shape[0] * (1 - FALLBACK_KEEP))):] = True
    return region


def road_region(road: np.ndarray, min_road: float = MIN_ROAD) -> tuple[np.ndarray, bool]:
    """Filled convex hull of the road pixels, or the bottom half when the road is too small."""
    if road.mean() < min_road:
        return _bottom(road.shape), True
    pts = cv2.findNonZero(road.astype(np.uint8))
    hull = cv2.convexHull(pts)
    region = np.zeros(road.shape, np.uint8)
    cv2.fillPoly(region, [hull], 1)
    region = region.astype(bool) | road
    if region.mean() < min_road:                 # degenerate hull (a line of pixels)
        return _bottom(road.shape), True
    return region, False


def apply_region(rgb: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Gray outside the region, cropped to the region's bounding box."""
    out = rgb.copy()
    out[~region] = GRAY
    ys, xs = np.nonzero(region)
    return np.ascontiguousarray(out[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


class RoadSegmenter:
    """SegFormer road segmentation; the model is loaded on first use."""

    def __init__(self, device: str | None = None, name: str = SEGMENTER):
        self.name, self.device, self._net, self._proc = name, device, None, None

    def _load(self):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._proc = SegformerImageProcessor.from_pretrained(self.name)
        self._net = SegformerForSemanticSegmentation.from_pretrained(self.name).eval().to(self.device)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        import torch
        if self._net is None:
            self._load()
        with torch.no_grad():
            x = self._proc(images=rgb, return_tensors="pt")["pixel_values"].to(self.device)
            logits = self._net(pixel_values=x).logits
            logits = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear",
                                                     align_corners=False)
        return (logits.argmax(1)[0] == ROAD_CLASS).cpu().numpy()


def road_only(rgb: np.ndarray, segmenter) -> RoadView:
    rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
    road = segmenter(rgb)
    region, fallback = road_region(road)
    return RoadView(apply_region(rgb, region), region, float(road.mean()), fallback)
