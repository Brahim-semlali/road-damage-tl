import json

import numpy as np
import pytest
import torch
from PIL import Image

from app.inference import discover_runs, load_run, predict, to_rgb
from src.models.factory import create_model

CLASSES = ["good", "satisfactory", "poor", "very_poor"]


def make_run(root, stamp="20260101-000000"):
    run = root / f"scratch_cnn__from_scratch__{stamp}"
    run.mkdir(parents=True)
    torch.manual_seed(0)
    torch.save(create_model("scratch_cnn", 4, pretrained=False).state_dict(), run / "best.pt")
    (run / "config.json").write_text(json.dumps(
        {"model": "scratch_cnn", "strategy": "from_scratch", "data": {"image_size": 224}}))
    np.savez(run / "predictions.npz", classes=np.array(CLASSES))
    return run


@pytest.fixture
def loaded(tmp_path):
    return load_run(make_run(tmp_path))


def test_discover_keeps_newest(tmp_path):
    make_run(tmp_path, "20260101-000000")
    newest = make_run(tmp_path, "20260202-000000")
    runs = discover_runs(tmp_path)
    assert len(runs) == 1
    assert runs["scratch_cnn"] == newest


def test_discover_missing_folder(tmp_path):
    assert discover_runs(tmp_path / "nope") == {}


def test_predict_shapes(loaded):
    rgb = np.random.default_rng(0).integers(0, 256, (400, 600, 3), dtype=np.uint8)
    p = predict(loaded, rgb)
    assert set(p.probs) == set(CLASSES)
    assert abs(sum(p.probs.values()) - 1) < 1e-5
    assert p.label == max(p.probs, key=p.probs.get)
    assert p.overlay.shape == (224, 224, 3)
    assert p.ms > 0


def test_predict_deterministic(loaded):
    rgb = np.random.default_rng(1).integers(0, 256, (300, 300, 3), dtype=np.uint8)
    a, b = predict(loaded, rgb), predict(loaded, rgb)
    for c in CLASSES:
        assert abs(a.probs[c] - b.probs[c]) < 1e-6


@pytest.mark.parametrize("mode", ["RGBA", "L"])
def test_to_rgb_modes(mode):
    img = Image.new(mode, (50, 40))
    rgb = to_rgb(img)
    assert rgb.shape == (40, 50, 3)
    assert rgb.dtype == np.uint8
