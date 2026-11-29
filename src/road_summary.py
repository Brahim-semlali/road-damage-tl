"""Full image vs road-only input: macro F1 of the same configurations on the same test set.

    python -m src.road_summary --full results/global_results.csv --road results/road/global_results.csv --out results/road

A drop of F1 with the road-only input measures how much of the score came from the rest of the image
(sky, buildings, framing: the image source of each class).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DELTA = "Δ F1 (road − full)"


def full_vs_road(full_csv: Path, road_csv: Path) -> pd.DataFrame:
    keep = ["Model", "Strategy", "F1-score"]
    full = pd.read_csv(full_csv)[keep].rename(columns={"F1-score": "F1 full image"})
    road = pd.read_csv(road_csv)[keep].rename(columns={"F1-score": "F1 road only"})
    t = road.merge(full, on=["Model", "Strategy"], how="inner")
    t[DELTA] = t["F1 road only"] - t["F1 full image"]
    return t[["Model", "Strategy", "F1 full image", "F1 road only", DELTA]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", type=Path, default=Path("results/global_results.csv"))
    ap.add_argument("--road", type=Path, default=Path("results/road/global_results.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/road"))
    a = ap.parse_args()
    t = full_vs_road(a.full, a.road)
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / "full_vs_road.csv", index=False)
    fmt = lambda c, v: f"{v:+.4f}" if c == DELTA else (f"{v:.4f}" if isinstance(v, float) else str(v))
    md = "\n".join(["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
                   + ["| " + " | ".join(fmt(c, v) for c, v in zip(t.columns, row)) + " |"
                      for row in t.itertuples(index=False)])
    (a.out / "full_vs_road.md").write_text(
        md + "\n\nSame fixed test set (310 images). Road only = SegFormer road region, gray elsewhere "
        "(src/data/road_mask.py). A negative Δ is the part of the score that came from outside the road.\n",
        encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
