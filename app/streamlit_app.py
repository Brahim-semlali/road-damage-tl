"""Road Damage Classification — demo app.

    streamlit run app/streamlit_app.py

Pages: Diagnostic (one model), Compare models (all available models), Results (tables and figures
from ``results/``; works without any checkpoint).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from PIL import Image

from app.inference import best_model, discover_runs, load_run, predict, to_rgb
from app.interpret import interpret_comparison, interpret_prediction, study_findings
from src.compare import MODEL_NAMES, MODEL_ORDER, STRATEGY_NAMES
from src.data.road_mask import RoadSegmenter, road_only

RESULTS = ROOT / "results"
EXAMPLES = ROOT / "app" / "examples"
MODELS = ROOT / "models"
MODELS_ROAD = ROOT / "models_road"      # models retrained on road-only images (notebook 04)
CLASS_INFO = {"good": "Good", "satisfactory": "Satisfactory", "poor": "Poor", "very_poor": "Very poor"}
DOWNLOAD_HELP = """
**No trained model found in `models/`.**

Download the 5 run folders from Google Drive (`MyDrive/road-damage-tl/runs/`) and extract them into
`models/` (one folder per run, each containing `config.json`, `best.pt` and `predictions.npz`):

- `scratch_cnn__from_scratch__20261126-224512`
- `alexnet__partial_finetune__20261126-234250`
- `convnextv2__full_finetune__20261127-140509`
- `nfnet_f1__full_finetune__20261128-135540`
- `vit_b16__full_finetune__20261128-011640`

The *Results* page works without them.
"""
BIAS_NOTE = (
    "**Dataset bias.** Each class comes from a different image source (`good`: dashcam images, "
    "`poor`/`satisfactory`: 600×600 street images, `very_poor`: web photos). A model may use these "
    "source cues instead of the road surface. Grad-CAM *road-focus ratio* (share of the heat map in "
    "the lower half of the image, where the road usually is) is reported below; photos from another "
    "source than the training set may be classified less reliably.")

st.set_page_config(page_title="Road Damage Classification", page_icon="🛣️", layout="wide")


@st.cache_resource(show_spinner="Loading model…")
def get_model(run: str):
    return load_run(Path(run))


@st.cache_resource(show_spinner="Loading the road segmentation model…")
def get_segmenter():
    return RoadSegmenter(device="cpu")


def prepare(rgb):
    """Input of the classifiers: the road region only (road mode) or the whole photo."""
    if not road_mode:
        return rgb, None
    return (view := road_only(rgb, get_segmenter())).image, view


def road_line(view) -> str:
    if view.fallback:
        return (f"Little road found ({view.road_fraction:.0%} of the pixels, close-up photo?): the models see the "
                "bottom half of the image.")
    return (f"The models only see the road region ({view.road_fraction:.0%} of the pixels are road); sky, "
            "buildings and roadside are hidden.")


def run_predict(model_run, inp, view):
    p = predict(get_model(str(model_run)), inp)
    if view is not None:
        p.road_focus = None        # the input is already the road: the lower-half ratio does not apply
    return p


def model_label(model: str, run: Path) -> str:
    strategy = run.name.split("__")[1]
    if strategy == "from_scratch":
        return f"{MODEL_NAMES.get(model, model)}"
    return f"{MODEL_NAMES.get(model, model)} ({STRATEGY_NAMES.get(strategy, strategy).lower()})"


def pick_image(key: str):
    """Uploaded photo or versioned example; returns (rgb array, caption) or (None, None)."""
    up = st.file_uploader("Road photo", type=["jpg", "jpeg", "png"], key=f"{key}_up")
    examples = sorted(EXAMPLES.glob("*.jpg")) if EXAMPLES.is_dir() else []
    if up is None and examples:
        choice = st.selectbox("…or a test-set example", ["—"] + [p.name for p in examples], key=f"{key}_ex")
        if choice != "—":
            return to_rgb(Image.open(EXAMPLES / choice)), f"Example: {choice}"
    if up is not None:
        try:
            return to_rgb(Image.open(up)), up.name
        except Exception:
            st.error("This file could not be read as an image.")
    return None, None


def prob_table(probs: dict) -> pd.DataFrame:
    return pd.DataFrame({"Probability": probs}).rename(index=CLASS_INFO)


def as_text(lines: list[str]) -> str:
    return "\n\n".join(["**Interpretation**", *lines])


def show_md(path: Path) -> None:
    if path.exists():
        st.markdown(path.read_text(encoding="utf-8"))


def show_img(path: Path, caption: str | None = None) -> None:
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🛣️ Road damage")
page = st.sidebar.radio("Page", ["Diagnostic", "Compare models", "Results"])
road_mode = st.sidebar.checkbox("Road only (segmentation)", value=True,
                                help="Hide everything but the road before classifying (removes the sky / framing "
                                     "cues of the dataset sources).")
road_runs = discover_runs(MODELS_ROAD)
runs = road_runs if road_mode and road_runs else discover_runs(MODELS)
ROAD_NOTE = None
if road_mode and not road_runs:
    ROAD_NOTE = ("Models trained on full images, applied to the road region (no road-trained model in "
                 "`models_road/` yet: train them with notebook 04).")
st.sidebar.markdown("**Available models**")
if runs:
    for m, r in runs.items():
        st.sidebar.markdown(f"- {model_label(m, r)}")
    missing = [MODEL_NAMES[m] for m in MODEL_ORDER if m not in runs]
    if missing and road_mode and road_runs:
        st.sidebar.caption("Not trained on road-only images yet: " + ", ".join(missing)
                           + " (notebook 04; or untick *Road only* to use the full-image models).")
    elif missing:
        st.sidebar.caption("Missing: " + ", ".join(missing)
                           + " (download its run folder from Drive `runs/` into `models/`).")
else:
    st.sidebar.warning("No model in `models/` — see the Diagnostic page.")
if road_mode:
    st.sidebar.caption("Road-trained models in use." if road_runs else "Road-trained models: none yet.")
st.sidebar.caption("Inference on CPU. Classes: good, satisfactory, poor, very poor.")

# ------------------------------------------------------------------ pages
if page == "Diagnostic":
    st.title("Diagnostic")
    if not runs:
        st.info(DOWNLOAD_HELP)
        st.stop()
    names = list(runs)
    scores = RESULTS / ("road" if road_mode and road_runs else "") / "global_results.csv"   # scores of the models in use
    default = best_model(names, scores)
    model = st.selectbox("Model", names, index=names.index(default),
                         format_func=lambda m: model_label(m, runs[m]) + (" — best test F1" if m == default else ""))
    rgb, caption = pick_image("diag")
    if rgb is not None:
        inp, view = prepare(rgb)
        p = run_predict(runs[model], inp, view)
        conf = p.probs[p.label]
        st.subheader(f"Prediction: {CLASS_INFO.get(p.label, p.label)} — {conf:.1%}")
        if ROAD_NOTE:
            st.caption(ROAD_NOTE)
        cols = st.columns(4 if view is not None else 3)
        cols[0].image(rgb, caption=caption, width="stretch")
        if view is not None:
            cols[1].image(inp, caption="What the model sees (road only)", width="stretch")
        cols[-2].image(p.overlay, caption="Grad-CAM (regions that drove the prediction)", width="stretch")
        cols[-1].bar_chart(prob_table(p.probs), horizontal=True, sort=False)
        cols[-1].caption(f"Inference time (CPU, forward pass): {p.ms:.0f} ms")
        st.info(as_text(interpret_prediction(p) + ([road_line(view)] if view is not None else [])))

elif page == "Compare models":
    st.title("Compare models")
    if not runs:
        st.info(DOWNLOAD_HELP)
        st.stop()
    rgb, caption = pick_image("cmp")
    if rgb is not None:
        inp, view = prepare(rgb)
        c1, c2, _ = st.columns([1, 1, 1])
        c1.image(rgb, caption=caption, width="stretch")
        if view is not None:
            c2.image(inp, caption="What the models see (road only)", width="stretch")
        if ROAD_NOTE:
            st.caption(ROAD_NOTE)
        gcsv = RESULTS / ("road" if road_mode and road_runs else "") / "global_results.csv"   # scores of the models in use
        table = pd.read_csv(gcsv) if gcsv.exists() else None
        summary = st.container()
        cols = st.columns(len(runs))
        preds = {}
        for col, (model, run) in zip(cols, runs.items()):
            p = run_predict(run, inp, view)
            preds[MODEL_NAMES.get(model, model)] = p
            col.markdown(f"**{model_label(model, run)}**")
            col.image(p.overlay, width="stretch")
            col.markdown(f"### {CLASS_INFO.get(p.label, p.label)}")
            col.caption(f"{p.probs[p.label]:.1%} confidence")
            col.caption(f"{p.ms:.0f} ms on CPU")
            if table is not None:
                row = table[(table.Model == MODEL_NAMES.get(model, model))
                            & (table.Strategy == STRATEGY_NAMES.get(run.name.split("__")[1]))]
                if len(row):
                    r = row.iloc[0]
                    col.caption(f"{r['Params (M)']:.1f} M parameters · test F1 {r['F1-score']:.3f}")

        summary.info(as_text(interpret_comparison(preds) + ([road_line(view)] if view is not None else [])))

else:
    st.title("Results")
    tabs = st.tabs(["Interpretation", "Global table", "Cross-validation", "Curves", "Grad-CAM & bias"])
    with tabs[0]:
        st.markdown("Key findings, computed from the result files of the experiments.")
        for line in study_findings(RESULTS, runs):
            st.markdown(f"- {line}")
        st.caption("Main limit: each class comes from a different image source, so part of the accuracy may "
                   "come from source cues; the scores are those of this dataset, not of any road photo.")
    tabs = tabs[1:]
    with tabs[0]:
        st.caption("Fixed test set (310 images). Runs > 1: mean over the runs, standard deviation in the F1 std column.")
        csv = RESULTS / "global_results.csv"
        if csv.exists():
            g = pd.read_csv(csv)
            cols = ["Model", "Strategy", "Runs", "Accuracy", "F1-score", "F1 std", "AUC", "Params (M)",
                    "Latency (ms)", "Training time (min)"]
            st.dataframe(g[[c for c in cols if c in g]], hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.4f")
                                        for c in ["Accuracy", "F1-score", "F1 std", "AUC"]}
                         | {c: st.column_config.NumberColumn(format="%.1f")
                            for c in ["Params (M)", "Latency (ms)", "Training time (min)"]})
            st.caption("Latency measured on a Tesla T4 GPU during evaluation (batch 1).")
        show_img(RESULTS / "accuracy_vs_cost.png", "Macro F1 vs. inference cost")
    with tabs[1]:
        show_md(RESULTS / "cv" / "cv_results.md")
        show_img(RESULTS / "cv" / "cv_f1_per_fold.png")
        st.markdown("**Paired comparison on the same folds**")
        show_md(RESULTS / "cv" / "cv_pairwise.md")
    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            show_img(RESULTS / "roc_best_per_model.png", "ROC curves (best strategy per model)")
        with c2:
            show_img(RESULTS / "confusion_best_per_model.png", "Confusion matrices")
        show_img(RESULTS / "val_curves.png", "Validation curves")
    with tabs[3]:
        st.warning(BIAS_NOTE)
        focus = RESULTS / "gradcam" / "road_focus_summary.csv"
        if focus.exists():
            f = pd.read_csv(focus)
            f.insert(0, "Model", f.model.map(MODEL_NAMES).fillna(f.model))
            f["strategy"] = f.strategy.map(STRATEGY_NAMES).fillna(f.strategy)
            st.dataframe(f[["Model", "strategy", "road_focus_mean", "correct", "errors"]]
                         .rename(columns={"strategy": "Strategy", "road_focus_mean": "Road focus (all test images)",
                                          "correct": "Road focus (correct)", "errors": "Road focus (errors)"})
                         .round(3), hide_index=True)
            st.caption("Road focus close to 0.5 or below: the model also looks at the upper half "
                       "(sky, buildings, vegetation). It is a proxy, the road does not always fill the lower half.")
        cams = sorted(p for p in (RESULTS / "gradcam").glob("*") if p.is_dir())
        if cams:
            sel = st.selectbox("Grad-CAM examples", cams, format_func=lambda p: p.name.replace("__", " / "))
            show_img(sel / "correct.png", "Correctly classified")
            show_img(sel / "errors.png", "Misclassified")
