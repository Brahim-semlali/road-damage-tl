import os

import numpy as np
import pandas as pd
from PIL import Image

from src.data.make_road_images import process
from src.road_summary import full_vs_road
from tests.test_road_mask import FakeSegmenter


def make_raw(tmp_path):
    raw = tmp_path / "raw"
    rows = []
    for i, (cls, ext) in enumerate([("good", "JPG"), ("poor", "png")]):
        p = raw / "set" / cls / f"{cls}_{i}.{ext}"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((40, 60, 3), 90, np.uint8)).save(p, format="JPEG" if ext == "JPG" else "PNG")
        rows.append({"path": f"set/{cls}/{p.name}", "label": cls})
    csv = tmp_path / "all.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return raw, csv


def test_process_writes_same_paths_and_stats(tmp_path):
    raw, csv = make_raw(tmp_path)
    out = tmp_path / "road"
    stats = process(raw, out, csv, FakeSegmenter())
    assert (out / "set/good/good_0.JPG").exists() and (out / "set/poor/poor_1.png").exists()
    assert len(stats) == 2 and set(stats.columns) >= {"path", "label", "road_fraction", "fallback"}
    assert (out / "road_stats.csv").exists()
    assert Image.open(out / "set/good/good_0.JPG").size == (60, 20)    # cropped to the road half


def test_process_skips_existing_outputs(tmp_path):
    raw, csv = make_raw(tmp_path)
    out = tmp_path / "road"
    process(raw, out, csv, FakeSegmenter())
    f = out / "set/good/good_0.JPG"
    os.utime(f, (1, 1))
    stats = process(raw, out, csv, FakeSegmenter())
    assert os.path.getmtime(f) == 1                                    # not rewritten
    assert len(stats) == 2                                             # stats still complete


def test_full_vs_road(tmp_path):
    cols = {"Model": ["ViT-B/16", "AlexNet"], "Strategy": ["Full fine-tuning", "Partial fine-tuning"]}
    pd.DataFrame(cols | {"F1-score": [0.954, 0.946]}).to_csv(tmp_path / "full.csv", index=False)
    pd.DataFrame({"Model": ["ViT-B/16"], "Strategy": ["Full fine-tuning"], "F1-score": [0.900]}).to_csv(
        tmp_path / "road.csv", index=False)
    t = full_vs_road(tmp_path / "full.csv", tmp_path / "road.csv")
    assert len(t) == 1
    assert abs(t.iloc[0]["Δ F1 (road − full)"] - (-0.054)) < 1e-9
