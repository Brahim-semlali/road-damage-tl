import io
import json

import numpy as np
import pytest
import torch
from PIL import Image

from app.inference import discover_runs, load_run, predict, to_rgb
from src.models.factory import create_model

CLASSES = ["good", "satisfactory", "poor", "very_poor"]


def make_run(root, stamp="20260101-000000", strategy="from_scratch"):
    run = root / f"scratch_cnn__{strategy}__{stamp}"
    run.mkdir(parents=True)
    torch.manual_seed(0)
    torch.save(create_model("scratch_cnn", 4, pretrained=False).state_dict(), run / "best.pt")
    (run / "config.json").write_text(json.dumps(
        {"model": "scratch_cnn", "strategy": strategy, "data": {"image_size": 224}}))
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


def test_best_model_from_results(tmp_path):
    import pandas as pd
    from app.inference import best_model
    csv = tmp_path / "global_results.csv"
    pd.DataFrame({"Model": ["ViT-B/16", "ConvNeXtV2-T", "AlexNet"], "Strategy": ["Full fine-tuning"] * 3,
                  "F1-score": [0.958, 0.962, 0.910]}).to_csv(csv, index=False)
    assert best_model(["alexnet", "convnextv2", "vit_b16"], csv) == "convnextv2"
    assert best_model(["alexnet", "vit_b16"], csv) == "vit_b16"        # best one not installed: next best
    assert best_model(["scratch_cnn"], tmp_path / "missing.csv") == "scratch_cnn"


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


def test_discover_newest_across_strategies(tmp_path):
    make_run(tmp_path, "20260101-000000", strategy="from_scratch")
    newest = make_run(tmp_path, "20260202-000000", strategy="aaa_strategy")
    assert discover_runs(tmp_path) == {"scratch_cnn": newest}


def test_discover_requires_predictions(tmp_path):
    run = make_run(tmp_path)
    (run / "predictions.npz").unlink()
    assert discover_runs(tmp_path) == {}


def test_predict_frees_gradients(loaded):
    predict(loaded, np.zeros((100, 100, 3), dtype=np.uint8))
    assert all(p.grad is None for p in loaded.net.parameters())


def test_to_rgb_applies_exif_orientation():
    img = Image.new("RGB", (40, 20))
    exif = img.getexif()
    exif[0x0112] = 6                      # rotate 90 degrees when displayed
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    assert to_rgb(Image.open(io.BytesIO(buf.getvalue()))).shape == (40, 20, 3)
