import numpy as np
import pytest
from PIL import Image

from src.data.road_mask import GRAY, RoadView, apply_region, road_only, road_region


def trapezoid(h=100, w=100, top=50):
    """Road map: a trapezoid from row `top` to the bottom, wider at the bottom."""
    road = np.zeros((h, w), bool)
    for y in range(top, h):
        half = int(5 + (y - top) * 0.9)
        road[y, max(0, w // 2 - half):min(w, w // 2 + half)] = True
    return road


def test_region_fills_potholes_inside_the_road():
    road = trapezoid()
    road[80:90, 45:55] = False                     # pothole: not labelled "road" by the segmenter
    region, fallback = road_region(road)
    assert not fallback
    assert region[80:90, 45:55].all()              # the damage stays visible
    assert not region[:45].any()                   # sky above the road is masked


def test_little_road_falls_back_to_bottom_half():
    road = np.zeros((100, 100), bool)
    road[95:, 50:60] = True                        # 0.5 % road: close-up photo
    region, fallback = road_region(road)
    assert fallback
    assert region[50:].all() and not region[:50].any()


def test_no_road_at_all_falls_back():
    region, fallback = road_region(np.zeros((40, 60), bool))
    assert fallback and region.shape == (40, 60) and region[20:].all()


def test_scattered_road_pixels_do_not_crash():
    road = np.zeros((100, 100), bool)
    road[::7, ::7] = True                          # many isolated pixels, above the threshold
    region, _ = road_region(road, min_road=0.01)
    assert region.shape == (100, 100) and region.any()


def test_apply_region_grays_outside_and_crops():
    rgb = np.full((100, 100, 3), 200, np.uint8)
    region, _ = road_region(trapezoid(top=50))
    out = apply_region(rgb, region)
    assert out.shape[0] == 50                      # cropped to the road rows 50..99
    assert (out[0, 0] == GRAY).all()               # corner outside the trapezoid is gray
    assert (out[-1, 50] == 200).all()              # road pixel kept


class FakeSegmenter:
    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        road = np.zeros((h, w), bool)
        road[h // 2:] = True
        return road


@pytest.mark.parametrize("mode", ["L", "RGBA", "RGB"])
def test_road_only_returns_rgb_view(mode):
    rgb = np.asarray(Image.new(mode, (64, 48)).convert("RGB"))
    view = road_only(rgb, FakeSegmenter())
    assert isinstance(view, RoadView)
    assert view.image.dtype == np.uint8 and view.image.ndim == 3 and view.image.shape[2] == 3
    assert view.image.shape[0] > 0 and view.image.shape[1] > 0
    assert 0.49 < view.road_fraction < 0.51 and not view.fallback
