"""Plain-language interpretation shown in the demo app.

Every sentence is built from a live model output or from the files in ``results/`` (and the
``predictions.npz`` of the runs in ``models/``): no result is written by hand here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from app.inference import Prediction
from src.compare import MODEL_NAMES

NAMES = {"good": "Good", "satisfactory": "Satisfactory", "poor": "Poor", "very_poor": "Very poor"}
HIGH, MODERATE = 0.8, 0.6          # confidence thresholds used in the sentences
FOCUS_LOW = 0.5                    # road focus below this: the model also looks at the upper half


def _n(c: str) -> str:
    return NAMES.get(c, c)


def confidence_level(conf: float) -> str:
    return "high" if conf >= HIGH else "moderate" if conf >= MODERATE else "low"


def interpret_prediction(p: Prediction) -> list[str]:
    ranked = sorted(p.probs.items(), key=lambda kv: kv[1], reverse=True)
    (c1, p1), (c2, p2) = ranked[0], ranked[1]
    lines = [f"The model classifies this road as **{_n(c1)}** with **{confidence_level(p1)} confidence** ({p1:.0%})."]
    if p1 < HIGH:
        lines.append(f"Second most likely class: **{_n(c2)}** ({p2:.0%}). "
                     + ("Poor and Satisfactory images come from the same source and are the most frequent "
                        "confusion of all models: check the photo visually."
                        if {c1, c2} == {"poor", "satisfactory"} else "The decision is not clear-cut."))
    if p.road_focus is not None:
        if p.road_focus < FOCUS_LOW:
            lines.append(f"Only {p.road_focus:.0%} of the Grad-CAM attention is in the lower half of the image: "
                         "the model also relies on the upper part (sky, buildings, vegetation), not only on the "
                         "road surface. Treat this prediction with caution (dataset bias).")
        else:
            lines.append(f"{p.road_focus:.0%} of the Grad-CAM attention is in the lower half of the image, "
                         "where the road surface usually is: the decision is mainly based on the road.")
    return lines


def interpret_comparison(preds: dict[str, Prediction]) -> list[str]:
    labels = [p.label for p in preds.values()]
    counts = sorted(((labels.count(c), c) for c in set(labels)), reverse=True)
    if len(counts) > 1 and counts[0][0] == counts[1][0]:
        lines = ["**No majority:** " + ", ".join(
            f"{_n(c)} ({k}: " + ", ".join(n for n, p in preds.items() if p.label == c) + ")" for k, c in counts)
            + ". The models disagree: the road is probably between two condition levels, or unlike the "
              "training images. Check the photo visually."]
        low = [n for n, p in preds.items() if p.road_focus is not None and p.road_focus < FOCUS_LOW]
        if low:
            lines.append("Looking mostly outside the road (road focus < 50%): " + ", ".join(low) + ".")
        return lines
    top = counts[0][1]
    agree = [n for n, p in preds.items() if p.label == top]
    others = [n for n in preds if n not in agree]
    if not others:
        lines = [f"**All {len(preds)} models agree: {_n(top)}** "
                 f"(confidence {min(preds[n].probs[top] for n in agree):.0%}–{max(preds[n].probs[top] for n in agree):.0%})."]
    else:
        lines = [f"**{len(agree)}/{len(preds)} models predict {_n(top)}**; "
                 + ", ".join(f"{n} predicts {_n(preds[n].label)}" for n in others) + "."]
    fastest = min(agree, key=lambda n: preds[n].ms)
    lines.append(f"Fastest model giving the majority answer: **{fastest}** ({preds[fastest].ms:.0f} ms on CPU).")
    low = [n for n, p in preds.items() if p.road_focus is not None and p.road_focus < FOCUS_LOW]
    if low:
        lines.append("Looking mostly outside the road (road focus < 50%): " + ", ".join(low) + ".")
    return lines


def _best_per_model(g: pd.DataFrame) -> pd.DataFrame:
    return g.loc[g.groupby("Model", sort=False)["F1-score"].idxmax()].reset_index(drop=True)


def study_findings(results: Path, runs: dict[str, Path]) -> list[str]:
    lines = []
    gfile = results / "global_results.csv"
    if gfile.exists():
        g = pd.read_csv(gfile)
        best = _best_per_model(g)
        scratch = best[best.Model.str.contains("scratch", case=False)]
        pre = best[~best.Model.str.contains("scratch", case=False)]
        top = best.loc[best["F1-score"].idxmax()]
        lines.append(f"**Best model on the fixed test set:** {top.Model} ({top.Strategy.lower()}), "
                     f"macro F1 = {top['F1-score']:.3f}.")
        if len(scratch) and len(pre):
            s = scratch.iloc[0]
            lines.append(f"**Transfer learning helps:** every pretrained model beats the CNN trained from scratch "
                         f"(F1 {s['F1-score']:.3f}); the gain of the best one is "
                         f"{top['F1-score'] - s['F1-score']:+.3f}." if (pre["F1-score"] > s["F1-score"]).all() else
                         f"**Transfer learning:** best pretrained gain over the scratch CNN = "
                         f"{top['F1-score'] - s['F1-score']:+.3f} F1.")
        if len(pre) > 1:
            spread = pre["F1-score"].max() - pre["F1-score"].min()
            std = g.loc[g.Runs > 1, "F1 std"].max() if "F1 std" in g and (g.Runs > 1).any() else np.nan
            noise = f", compared with a run-to-run standard deviation of up to {std:.3f} (repeated runs)" \
                if not np.isnan(std) else ""
            lines.append(f"**The pretrained models are close:** their best F1 scores differ by only {spread:.3f}"
                         f"{noise}. On this dataset, the choice of architecture matters less than using "
                         "pretrained weights.")
            full = (pre.Strategy == "Full fine-tuning").sum()
            pg = g[g.Model.isin(pre.Model)]
            worst = pg.loc[pg.groupby("Model", sort=False)["F1-score"].idxmin()]
            fe = (worst.Strategy == "Feature extraction").sum()
            lines.append(f"**Strategy:** full fine-tuning is the best strategy for {full} of the {len(pre)} "
                         f"pretrained models; feature extraction (frozen backbone) is the weakest for {fe} of them.")
            light = pre.loc[pre["Latency (ms)"].idxmin()]
            if light.Model != top.Model:
                lines.append(f"**Cost vs. performance:** {light.Model} reaches F1 {light['F1-score']:.3f} with "
                             f"{light['Params (M)']:.0f} M parameters and {light['Latency (ms)']:.1f} ms per image (fastest), against "
                             f"{top['Params (M)']:.0f} M and {top['Latency (ms)']:.1f} ms for {top.Model} "
                             f"({top['F1-score'] - light['F1-score']:+.3f} F1).")
    cvf = results / "cv" / "cv_per_fold.csv"
    if cvf.exists():
        cv = pd.read_csv(cvf)
        cv["cfg"] = cv.model + "/" + cv.strategy
        piv = cv.pivot_table(index="fold", columns="cfg", values="test_f1_macro")
        means = piv.mean().sort_values(ascending=False)
        name = lambda c: MODEL_NAMES.get(c.split("/")[0], c.split("/")[0])
        lines.append("**Cross-validation (5 folds, mean macro F1 on the held-out folds):** "
                     + " > ".join(f"{name(c)} ({m:.3f})" for c, m in means.items()) + ".")
        sc = [c for c in piv if c.startswith("scratch")]
        if sc and means.index[0] != sc[0]:
            pair = piv[[means.index[0], sc[0]]].dropna()
            p = stats.ttest_rel(pair.iloc[:, 0], pair.iloc[:, 1]).pvalue
            lines.append(f"The gain of {name(means.index[0])} over the scratch CNN is "
                         f"{(pair.iloc[:, 0] - pair.iloc[:, 1]).mean():+.3f} F1 (paired t-test p = {p:.3f}); "
                         "with only 5 folds the tests have little power: see the paired comparison table for the other pairs.")
    conf = []
    for model, run in runs.items():
        f = run / "predictions.npz"
        if f.exists():
            d = np.load(f, allow_pickle=True)
            cls = [str(c) for c in d["classes"]]
            if "poor" in cls and "satisfactory" in cls:
                y, yp = d["y_true"], d["probs"].argmax(1)
                ip, isat = cls.index("poor"), cls.index("satisfactory")
                err = y != yp
                ps = ((y == ip) & (yp == isat)) | ((y == isat) & (yp == ip))
                conf.append((ps.sum() / max(err.sum(), 1), ((y == ip) & (yp == isat)).sum() / max((y == ip).sum(), 1)))
    if conf:
        share = np.array(conf)
        lines.append(f"**Main error:** Poor ↔ Satisfactory confusions make {share[:, 0].min():.0%}–"
                     f"{share[:, 0].max():.0%} of the errors; {share[:, 1].min():.0%}–{share[:, 1].max():.0%} "
                     "of the Poor roads are predicted Satisfactory. Both classes come from the same image "
                     "source, so this is the case where the models must really read the road surface.")
    focus = results / "gradcam" / "road_focus_summary.csv"
    if focus.exists():
        f = pd.read_csv(focus).sort_values("road_focus_mean", ascending=False)
        low = f[f.road_focus_mean < FOCUS_LOW]
        lines.append("**Explainability (Grad-CAM road focus):** "
                     + ", ".join(f"{MODEL_NAMES.get(m, m)} {v:.3f}" for m, v in zip(f.model, f.road_focus_mean))
                     + ". " + (f"{', '.join(MODEL_NAMES.get(m, m) for m in low.model)} look(s) at the upper half of the image as much as at the road, "
                        "a sign that the dataset bias (one image source per class) can be exploited."
                        if len(low) else "All models focus mostly on the lower half of the image."))
    return lines
