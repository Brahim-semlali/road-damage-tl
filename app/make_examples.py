"""Copy a few test-set images into ``app/examples/`` (small JPEGs) so the demo works without a photo.

Run where the dataset is available (e.g. Colab, after the setup cell of a notebook)::

    python -m app.make_examples --data-root /content/data/raw
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("data/splits/test.csv"))
    ap.add_argument("--out", type=Path, default=Path("app/examples"))
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(args.split)
    picked = test.groupby("label", group_keys=False).apply(
        lambda g: g.sample(min(args.per_class, len(g)), random_state=args.seed))
    for label, g in picked.groupby("label"):
        for i, path in enumerate(g.path, 1):
            img = Image.open(args.data_root / path).convert("RGB")
            img.thumbnail((args.max_side, args.max_side))
            img.save(args.out / f"{label}_{i}.jpg", quality=85)
            print(f"{label}_{i}.jpg  <-  {path}")


if __name__ == "__main__":
    main()
