"""Write the road-only version of every image (run once, on GPU if available).

    python -m src.data.make_road_images --raw data/raw --out data/road

The output folder has the same relative paths as the split CSVs, so training is unchanged:
``python -m src.train ... --data-root data/road --out runs_road``. ``road_stats.csv`` records, for each
image, the share of road pixels found and whether the bottom-half fallback was used. Resumable: images
already written (and listed in the stats) are skipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

from src.data.road_mask import RoadSegmenter, road_only

STATS = "road_stats.csv"


def _save(img: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "PNG" if path.suffix.lower() == ".png" else "JPEG"
    Image.fromarray(img).save(path, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))


def process(raw: Path, out: Path, csv: Path, segmenter, save_every: int = 50) -> pd.DataFrame:
    df = pd.read_csv(csv)[["path", "label"]]
    out.mkdir(parents=True, exist_ok=True)
    stats_file = out / STATS
    done = pd.read_csv(stats_file) if stats_file.exists() else pd.DataFrame(
        columns=["path", "label", "road_fraction", "fallback"])
    known = set(done.path)
    rows = done.to_dict("records")
    todo = df[[not ((out / p).exists() and p in known) for p in df.path]]
    for i, r in enumerate(tqdm(todo.itertuples(), total=len(todo), desc="road-only images")):
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(raw / r.path)).convert("RGB"))
        view = road_only(rgb, segmenter)
        _save(view.image, out / r.path)
        rows = [x for x in rows if x["path"] != r.path]
        rows.append({"path": r.path, "label": r.label, "road_fraction": view.road_fraction,
                     "fallback": view.fallback})
        if (i + 1) % save_every == 0:
            pd.DataFrame(rows).to_csv(stats_file, index=False)
    stats = pd.DataFrame(rows)
    stats.to_csv(stats_file, index=False)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/road"))
    ap.add_argument("--csv", type=Path, default=Path("data/splits/all.csv"))
    a = ap.parse_args()
    stats = process(a.raw, a.out, a.csv, RoadSegmenter())
    print(f"{len(stats)} images written to {a.out}")
    print(stats.groupby("label").agg(road_fraction=("road_fraction", "mean"), fallback=("fallback", "mean")).round(3))


if __name__ == "__main__":
    main()
