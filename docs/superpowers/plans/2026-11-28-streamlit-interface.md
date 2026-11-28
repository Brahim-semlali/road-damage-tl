# Streamlit Demo Interface Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local, offline Streamlit app (Diagnostic / Compare models / Results) plus an ONNX export script.

**Architecture:** `app/inference.py` holds all model logic (discover runs in `models/`, load, predict,
Grad-CAM) reusing `src/`; `app/streamlit_app.py` is UI only and reads tables/figures from `results/`.
`src/export_onnx.py` is independent.

**Tech Stack:** Python 3.12 venv (`.venv`), PyTorch 2.15 CPU, timm, pytorch-grad-cam, Streamlit 1.67, onnx/onnxruntime, pytest.

**Spec:** `docs/superpowers/specs/2026-11-28-streamlit-interface-design.md`

## Global Constraints
- CPU only, offline; no number shown that is not read from `results/` or computed live by a model.
- Checkpoints in git-ignored `models/<model>__<strategy>__<stamp>/{config.json, best.pt, predictions.npz}`; any subset may be present.
- Preprocessing only through `src.data.transforms.eval_transforms(image_size)`; Grad-CAM layers only through `src.explain.gradcam.target_layers` / `vit_reshape`.
- Display names from `src.compare.MODEL_NAMES` / `STRATEGY_NAMES`; model order `MODEL_ORDER`.
- UI text in English. No Claude attribution in commits.

## Review Focus
- Uploaded PNG with alpha channel or grayscale JPEG → converted to RGB, no crash (test in Task 1).
- Two runs of the same model in `models/` → the newest stamp is used, no duplicate entry (test in Task 1).
- `models/` empty or missing → Diagnostic/Compare show how to download checkpoints; Results still works (Task 2 manual check).
- Very large photo (e.g. 4000×3000) → resized by `eval_transforms`, overlay shown at 224×224 (covered by Task 1 test with a 600×400 image).
- Grad-CAM leaves gradients enabled / model in train mode → predictions stay deterministic across two calls (test in Task 1).

---

### Task 1: Inference module

**Files:**
- Create: `app/__init__.py` (empty), `app/inference.py`
- Test: `tests/test_inference.py`

**Interfaces:**
- Produces:
  - `RUN_DIR = Path("models")`
  - `discover_runs(root: Path = RUN_DIR) -> dict[str, Path]` — key = model id (`"vit_b16"`), value = newest run folder containing `best.pt`; ordered by `MODEL_ORDER`.
  - `@dataclass LoadedModel: model: str; strategy: str; net: nn.Module; classes: list[str]; image_size: int`
  - `load_run(run: Path) -> LoadedModel` — classes from `predictions.npz["classes"]`, `image_size` from `config["data"]["image_size"]`, `pretrained=False`, CPU, `eval()`.
  - `to_rgb(img: PIL.Image.Image) -> np.ndarray` (uint8 H×W×3).
  - `@dataclass Prediction: label: str; probs: dict[str, float]; overlay: np.ndarray; ms: float`
  - `predict(m: LoadedModel, rgb: np.ndarray, with_cam: bool = True) -> Prediction` — `ms` = forward pass only (no CAM); overlay = `show_cam_on_image` on the 224×224 resized image for the predicted class (zeros-free: if `with_cam=False`, overlay is the resized image).

- [ ] **Step 1: Write failing tests** (build a fake run in `tmp_path`: random-init `create_model("scratch_cnn", 4, pretrained=False)` state_dict saved as `best.pt`, `config.json` with `{"model":"scratch_cnn","strategy":"from_scratch","data":{"image_size":224}}`, `predictions.npz` with `classes=np.array(["good","satisfactory","poor","very_poor"])`)
  - `test_discover_keeps_newest`: two folders `scratch_cnn__from_scratch__20260101-000000` and `...__20260202-000000` → returns the 20260202 one, `len == 1`.
  - `test_predict_shapes`: 600×400 random RGB → `set(p.probs) == set(classes)`, `abs(sum(probs)-1) < 1e-5`, `p.label == max(probs, key=probs.get)`, `p.overlay.shape == (224,224,3)`, `p.ms > 0`.
  - `test_predict_deterministic`: two calls → identical probs (to 1e-6).
  - `test_to_rgb_modes`: RGBA and L PIL images → shape `(h,w,3)`, dtype uint8.
- [ ] **Step 2:** `.venv\Scripts\python -m pytest tests/test_inference.py -q` → fails (module missing).
- [ ] **Step 3:** Implement `app/inference.py` per Interfaces (ViT: pass `reshape_transform=vit_reshape(net)` to `GradCAM`; run under `torch.no_grad()` for the timed forward, CAM separately).
- [ ] **Step 4:** Same pytest → 4 passed.
- [ ] **Step 5:** Commit `app/__init__.py app/inference.py tests/test_inference.py` — "Add inference module for the demo app".

### Task 2: Streamlit app (3 pages) + examples + README

**Files:**
- Create: `app/streamlit_app.py`, `app/make_examples.py`
- Modify: `README.md` (new "Demo app" section), `requirements.txt` (add `streamlit`)

**Interfaces:**
- Consumes: Task 1 (`discover_runs`, `load_run` wrapped in `st.cache_resource`, `to_rgb`, `predict`).
- `make_examples.py --data-root <raw> --out app/examples --per-class 2 --seed 42`: picks from `data/splits/test.csv`, resizes longest side to 512, saves `<label>_<n>.jpg` (quality 85). Run where the dataset exists (Colab); the app hides the example picker when `app/examples/` is empty.

- [ ] **Step 1:** Sidebar: page radio (`Diagnostic`, `Compare models`, `Results`) and list of available models (from `discover_runs`), with the download instructions if none.
- [ ] **Step 2:** Diagnostic: uploader (jpg/jpeg/png) or example selectbox; model selectbox (default `vit_b16` if present); show predicted label + confidence, horizontal bar chart of the 4 probabilities, original and Grad-CAM side by side, `ms`.
- [ ] **Step 3:** Compare: one column per available model: name, label, confidence, overlay, `ms`, params (M) from `results/global_results.csv` (row of that model's best strategy).
- [ ] **Step 4:** Results: render `results/global_results.md`, `results/cv/cv_results.md`, `results/cv/cv_pairwise.md`; images `roc_best_per_model.png`, `confusion_best_per_model.png`, `accuracy_vs_cost.png`, `cv/cv_f1_per_fold.png`, Grad-CAM `correct.png`/`errors.png` per model (selectbox); dataset-bias warning citing `results/gradcam/road_focus_summary.csv`. Each file shown only if it exists.
- [ ] **Step 5: Verify:** `.venv\Scripts\streamlit run app/streamlit_app.py`; in the browser: upload a test photo on each page, switch models, open Results; temporarily rename `models/` → sidebar shows instructions and Results still renders. Also `python -m pytest -q` still green.
- [ ] **Step 6:** README "Demo app" section: venv + `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` + `pip install -r requirements.txt`, which 5 run folders to download from Drive into `models/`, `streamlit run app/streamlit_app.py`.
- [ ] **Step 7:** Commit — "Add Streamlit demo app (diagnostic, model comparison, results)".

### Task 3: ONNX export (bonus)

**Files:**
- Create: `src/export_onnx.py`; Test: `tests/test_export_onnx.py`

**Interfaces:**
- Consumes: `app.inference.load_run`.
- Produces: `export(run: Path, out: Path, opset: int = 17) -> float` — writes `out`, returns max |PyTorch − ONNX Runtime| softmax difference on a random input; CLI `python -m src.export_onnx --run models/<run> --out exports/<run>.onnx`; `exports/` git-ignored (`*.onnx` already is).

- [ ] **Step 1:** Failing test `test_export_matches_pytorch` (fake scratch run as in Task 1) → `export(...) < 1e-4` and file exists.
- [ ] **Step 2:** Run → fails. **Step 3:** Implement (`torch.onnx.export`, dynamic batch axis, input name `image`, output `logits`). **Step 4:** Run → pass; then export the 5 real runs and print the differences.
- [ ] **Step 5:** README one-liner in "Demo app"; commit — "Add ONNX export with PyTorch/ONNX Runtime check".
