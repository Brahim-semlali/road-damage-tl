# Road-only input Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Models see only the road region (training, test and demo app), and the effect is measured.

**Architecture:** A road segmenter (SegFormer-B0 Cityscapes) gives road pixels; their filled convex hull,
cropped, gray outside, is the model input (fallback: bottom half when < 10 % road). Images are preprocessed
once into a parallel folder so `src.train` is unchanged; the app applies the same function live.

**Tech Stack:** PyTorch, transformers (SegFormer), OpenCV, Streamlit, pytest.

**Spec:** docs/superpowers/specs/2026-11-29-road-only-input-design.md

## Global Constraints
- Segmenter: `nvidia/segformer-b0-finetuned-cityscapes-512-1024`, road = class 0.
- `MIN_ROAD = 0.10` (fallback below), fallback keeps the bottom 50 %, gray value 128.
- Preprocessed images keep the exact relative path of `data/splits/all.csv` (same file name and extension).
- First retraining: scratch_cnn/from_scratch, alexnet/partial_finetune, vit_b16/full_finetune → `runs_road/`.
- No Claude attribution in commits.

## Review Focus
1. Image with no road pixel at all (close-up, indoor) → fallback bottom half, no crash.
2. Grayscale / RGBA / tiny images → `road_only` returns an RGB uint8 image of non-zero size.
3. Road found only in a few scattered pixels → hull still valid (≥ 3 points) or fallback.
4. Rerunning the preprocessing after an interruption → existing outputs skipped, stats complete.
5. App with no `models_road/` → uses full-image models on the road view and says so.

---

### Task 1: road_mask module
**Files:** Create `src/data/road_mask.py`; Test `tests/test_road_mask.py`; Modify `requirements.txt` (+ `transformers>=4.40`).

**Interfaces — Produces:**
- `road_region(road: np.ndarray[bool HxW], min_road=0.10) -> tuple[np.ndarray[bool HxW], bool]` (region, fallback_used)
- `apply_region(rgb: np.ndarray, region: np.ndarray) -> np.ndarray` (gray 128 outside, cropped to bbox)
- `class RoadSegmenter(device=None)`: `__call__(rgb) -> bool HxW road map` (lazy model load)
- `@dataclass RoadView(image, region, road_fraction, fallback)`; `road_only(rgb, segmenter) -> RoadView`

- [ ] Tests (fake segmenter, no download): hull fills a hole inside the road (pothole pixels False inside a road trapezoid become True); `road.mean() < 0.10` → fallback True and region = bottom half; empty road map → fallback; `apply_region` output gray above the road and cropped to bbox height; `road_only` with a fake segmenter on L/RGBA-converted input returns RGB uint8.
- [ ] Run → FAIL (module missing). Implement. Run → PASS. Commit.

### Task 2: preprocessing script and full-vs-road table
**Files:** Create `src/data/make_road_images.py`, `src/road_summary.py`; Test `tests/test_road_preprocess.py`.

**Interfaces — Consumes:** Task 1. **Produces:**
- `process(raw: Path, out: Path, csv: Path, segmenter) -> pd.DataFrame` (writes images + `out/road_stats.csv`: path,label,road_fraction,fallback; skips existing outputs)
- CLI `python -m src.data.make_road_images --raw data/raw --out data/road [--csv data/splits/all.csv]`
- `full_vs_road(full_csv: Path, road_csv: Path) -> pd.DataFrame` (Model, Strategy, F1 full, F1 road, Δ) and CLI writing `results/road/full_vs_road.md`.

- [ ] Tests: `process` on 2 tiny images with a fake segmenter writes both files at the same relative paths and a stats CSV with 2 rows; second call does not rewrite (mtime unchanged); `full_vs_road` joins on Model+Strategy and Δ = road − full.
- [ ] FAIL → implement → PASS → commit.

### Task 3: app "Road only" option
**Files:** Modify `app/streamlit_app.py`; Modify `app/inference.py` (no API change needed beyond reuse).

**Interfaces — Consumes:** `RoadSegmenter`, `road_only`, `discover_runs(ROOT/"models_road")`.
- [ ] Sidebar checkbox "Road only (segmentation)" default True; cached segmenter (`st.cache_resource`).
- [ ] Diagnostic/Compare: image → `road_only` → show road view; runs = road runs if any, else full runs + caption "models trained on full images, applied to the road view".
- [ ] Verify in browser with the user photo: Diagnostic ViT no longer predicts Good. Commit.

### Task 4: Colab notebook 04 and docs
**Files:** Create `notebooks/04_road_only_colab.ipynb` (generated); Modify `README.md`.
- [ ] Cells: setup (as notebook 03, + `pip install transformers`), preprocessing to `/content/data/road` with archive cached on Drive `datasets/road_images.zip`, sanity check, training loop of the 3 configs into `DRIVE_ROOT/runs_road` (skip done), `src.compare --runs runs_road --out results/road`, `src.road_summary`, zip of `results/road` to download.
- [ ] README section "Road-only input". Full test suite green. Commit and push.
