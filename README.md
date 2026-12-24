# Road Damage Classification via Transfer Learning

**Master ISI S3 — Deep Learning project (FSSM, Université Cadi Ayyad), 2025-2026**

We compare a CNN trained from scratch with four ImageNet-pretrained architectures
(**AlexNet, ConvNeXtV2, NFNet-F1, ViT-Base/16**) for road-damage image classification,
under three transfer-learning strategies:

| Strategy | What is trained |
|---|---|
| Feature extraction | Backbone frozen, only the classification head is trained |
| Partial fine-tuning | Last blocks of the backbone + head |
| Full fine-tuning | Whole network (lower learning rate on the backbone) |

Models are compared on accuracy, precision, recall, F1-score, ROC/AUC, number of parameters,
training time and inference latency. Predictions are explained with Grad-CAM.

> **Status:** all 5 models trained (13 configurations, 19 GPU runs). Results: [`results/global_results.md`](results/global_results.md), figures in [`results/`](results/), Grad-CAM in [`results/gradcam/`](results/gradcam/). Next: cross-validation and paper.

## Dataset

Road Damage Classification and Assessment (Kaggle):
<https://www.kaggle.com/datasets/prudhvignv/road-damage-classification-and-assessment>

After cleaning: **2,066 images, 4 classes** (road condition levels), stratified split 70/15/15:

| Class | Train | Val | Test | Total |
|---|---|---|---|---|
| good | 592 | 126 | 127 | 845 |
| satisfactory | 358 | 77 | 77 | 512 |
| poor | 275 | 59 | 59 | 393 |
| very_poor | 221 | 48 | 47 | 316 |
| **Total** | **1,446** | **310** | **310** | **2,066** |

> ⚠️ **Dataset bias:** each class comes from a different image source (`good`: 1929×1430 dashcam
> images; `poor`/`satisfactory`: 600×600 street images; `very_poor`: web photos of various sizes).
> Models may exploit these source cues instead of the road surface; we check this with Grad-CAM
> and by analysing the `poor` vs `satisfactory` confusion (same source).

Images are **not** stored in this repository. Only the split files (`data/splits/*.csv`)
are versioned, so that every team member uses exactly the same train/validation/test images.

## Repository structure

```
configs/          experiment configurations (YAML) — shared training conditions in base.yaml
data/raw/         raw images (git-ignored)
data/splits/      reproducible train/val/test CSVs (versioned)
notebooks/        exploration notebooks
src/data/         make_splits.py (cleaning + split), eda.py (figures)
src/models/       model factory and freezing strategies
src/explain/      Grad-CAM / ViT explainability
src/utils/        reproducibility helpers
app/              Streamlit demo app (diagnostic, model comparison, results)
models/           trained checkpoints for the demo app (git-ignored, from Drive)
results/          figures and tables used in the paper
paper/            scientific paper (English)
docs/             team organisation and planning
```

## Installation

```bash
git clone https://github.com/Brahim-semlali/road-damage-tl.git
cd road-damage-tl
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Running on Google Colab (recommended)

All experiments are run on Google Colab (free T4 GPU).

1. Open [`notebooks/00_colab_setup.ipynb`](notebooks/00_colab_setup.ipynb) in Colab
   (*File > Open notebook > GitHub*, paste the repository URL).
2. No setup needed. If Kaggle asks for authentication, log in in the box shown in the cell output.
3. Run all cells: the notebook mounts Google Drive, clones this repository, downloads the dataset
   (cached on Drive), creates the split and the EDA figures.

Persistent files (dataset archive, checkpoints, MLflow runs, results) are stored on Google Drive in
`MyDrive/road-damage-tl/`; images are unzipped to the local Colab disk at each session for speed.

## Local usage

```bash
# 1. Download the dataset (requires a Kaggle API token in ~/.kaggle/kaggle.json)
kaggle datasets download -d prudhvignv/road-damage-classification-and-assessment -p data/raw --unzip

# 2. Clean the data and create the reproducible stratified split (70/15/15, seed 42)
python -m src.data.make_splits --raw data/raw

# 3. Exploratory data analysis (figures in results/eda/)
python -m src.data.eda --raw data/raw
```

### Training

One script trains every model with every strategy under the same conditions (`configs/base.yaml`):

```bash
# Baseline CNN from scratch
python -m src.train --model scratch_cnn --data-root data/raw --out runs

# Pretrained models: alexnet | convnextv2 | nfnet_f1 | vit_b16
# Strategies: feature_extraction | partial_finetune | full_finetune
python -m src.train --model convnextv2 --strategy feature_extraction --data-root data/raw --out runs

# Quick sanity check (1 epoch, 2 batches)
python -m src.train --model alexnet --strategy full_finetune --epochs 1 --max-batches 2
```

On Colab, use [`notebooks/01_train_colab.ipynb`](notebooks/01_train_colab.ipynb) (choose `MODEL` in the first cell;
its 3 strategies are trained one after the other). Each run saves its learning curves, confusion matrix, test metrics
(accuracy, macro precision/recall/F1, AUC), parameter count, training time, peak GPU memory,
inference latency and test predictions, and logs them to MLflow.

| Strategy | Trainable part (see `src/models/factory.py`) |
|---|---|
| Feature extraction | new classification layer only |
| Partial fine-tuning | last backbone stage + head (AlexNet: last 2 conv + FC layers; ViT: last 4 blocks) |
| Full fine-tuning | all layers (backbone LR = 1e-5, head LR = 1e-3) |

**On a local GPU** (fixed 50 epochs without early stopping, several seeds, resumable):
`python -m src.campaign check|pilot|full|road`, see [`docs/entrainement_gpu_local.md`](docs/entrainement_gpu_local.md).
Single run: `--no-early-stopping`, `--patience`, `--seed`, and `--resume <run folder>` after an interruption.

### Comparison and explainability

```bash
# Global results table, ROC curves, confusion matrices, learning curves, performance vs cost
python -m src.compare --runs runs --out results

# Grad-CAM (all 5 architectures, incl. ViT) + road-focus ratio, for one run
python -m src.explain.gradcam --run runs/<model>__<strategy>__<timestamp> --data-root data/raw
```

On Colab: [`notebooks/02_analysis_colab.ipynb`](notebooks/02_analysis_colab.ipynb).

### Cross-validation

Stratified 5-fold cross-validation on the train+val pool (1,756 images, folds in `data/splits/cv/`).
For each fold the model is trained on the other folds (15 % of them kept for choosing the best epoch) and evaluated
on the held-out fold, so every pool image is evaluated once; each fold model is also scored on the fixed
test set (310 images). Configurations: the baseline and the best strategy of the main experiments.

```bash
python -m src.data.make_folds                       # creates data/splits/cv/ (already versioned)
python -m src.train --model vit_b16 --strategy full_finetune --splits-dir data/splits/cv/fold0        --extra-test data/splits/test.csv --out runs_cv/fold0 --data-root data/raw
python -m src.cv_summary --runs runs_cv --out results/cv   # mean ± std, per-fold figure, paired tests
```

On Colab: [`notebooks/03_cross_validation_colab.ipynb`](notebooks/03_cross_validation_colab.ipynb)
(resumable, several accounts can run it at the same time).

**Results** (5/5 folds for each configuration, mean ± std over folds; full table in
[`results/cv/cv_results.md`](results/cv/cv_results.md), per-fold values in `results/cv/cv_per_fold.csv`):

| Configuration | CV accuracy | CV macro F1 | CV AUC | Fixed-test macro F1 |
|---|---|---|---|---|
| CNN (scratch) / from scratch | 0.964 ± 0.009 | 0.957 ± 0.010 | 0.994 ± 0.003 | 0.932 ± 0.006 |
| AlexNet / partial fine-tuning | 0.968 ± 0.009 | 0.963 ± 0.010 | 0.993 ± 0.003 | 0.942 ± 0.004 |
| ViT-B/16 / full fine-tuning | 0.976 ± 0.006 | 0.972 ± 0.007 | 0.994 ± 0.003 | 0.947 ± 0.009 |

- The ranking of the main experiments is confirmed: ViT-B/16 > AlexNet PFT > scratch CNN, on the
  held-out folds and on the fixed test set.
- Paired comparison on the same folds ([`results/cv/cv_pairwise.md`](results/cv/cv_pairwise.md)): ViT vs.
  scratch CNN +0.015 F1 (paired t-test p = 0.003, Wilcoxon p = 0.062, the smallest value possible with
  5 folds); AlexNet vs. scratch (+0.006) and ViT vs. AlexNet (+0.009) are not significant (p > 0.27).
- Held-out-fold scores are 2–3 points higher than on the fixed test set for every configuration, so the
  fixed test set appears harder than the pool; comparisons are made within the same evaluation set.

![F1 per fold](results/cv/cv_f1_per_fold.png)

## Demo app (Streamlit)

A local app to try the trained models on a road photo and browse the results (CPU, works offline).

- **Diagnostic**: predicted condition, class probabilities, Grad-CAM overlay and CPU inference time.
- **Compare models**: the same photo through the 5 models side by side.
- **Results**: global table, cross-validation, ROC / confusion matrices, Grad-CAM and dataset-bias check
  (needs no checkpoint).

```bash
python -m venv .venv                     # Python 3.10-3.12
.venv\Scripts\activate                    # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Checkpoints are not in Git. Download these run folders from `MyDrive/road-damage-tl/runs/` and
extract them into `models/` (each with `config.json`, `best.pt`, `predictions.npz`, ~1.2 GB in total):
`scratch_cnn__from_scratch__20261126-224512`, `alexnet__partial_finetune__20261126-234250`,
`convnextv2__full_finetune__20261127-140509`, `nfnet_f1__full_finetune__20261128-135540`,
`vit_b16__full_finetune__20261128-011640`. The app uses whichever of them are present.
Example images: `python -m app.make_examples --data-root <raw images>` (run where the dataset is).
ONNX export (checked against PyTorch, max softmax difference < 1e-6 for the 5 models): `python -m src.export_onnx --run models/*` writes `exports/<model>.onnx` (git-ignored).

## Mobile app (React Native / Expo)

[`mobile/`](mobile/) is a phone app (iPhone and Android, through Expo Go): take a photo of a road and get its
condition, the Grad-CAM, the road-only view and the comparison of the 5 models. The phone sends the photo to
[`api/server.py`](api/server.py), a FastAPI server on the PC that reuses the demo's inference code
(`python -m api.server`, same Wi-Fi). Setup: [`mobile/README.md`](mobile/README.md).

**Demo video:** [`mobile/demo/road_damage_mobile_demo.mp4`](mobile/demo/road_damage_mobile_demo.mp4)

## Road-only input (removing the image-source bias)

Each class comes from a different image source, so a model can classify the sky or the framing instead of the
road. Example: on a photo of a damaged highway with a large sky, ViT-B/16 and AlexNet predicted *Good*
(Grad-CAM on the sky); restricted to the road, the 5 models predict *Very poor* (85–95 %).

[`src/data/road_mask.py`](src/data/road_mask.py) keeps only the road region: SegFormer-B0 (Cityscapes) finds the
road pixels, their filled convex hull is kept (potholes inside the road stay visible), the rest is gray and the
image is cropped; when less than 10 % road is found (close-ups) the bottom half is kept.

```bash
python -m src.data.make_road_images --raw data/raw --out data/road      # once (GPU recommended)
python -m src.train --model vit_b16 --strategy full_finetune --data-root data/road --out runs_road --tag road
python -m src.compare --runs runs_road --out results/road
python -m src.road_summary                                             # results/road/full_vs_road.md
```

**Results** (same fixed test set, one run per road-only configuration; [`results/road/`](results/road/)):

| Configuration | Macro F1 full image | Macro F1 road only | Δ |
|---|---|---|---|
| CNN (scratch) / from scratch | 0.916 | 0.891 | −0.025 |
| AlexNet / partial fine-tuning | 0.946 (3 runs, std 0.004) | 0.910 | −0.036 |
| ConvNeXtV2-T / full fine-tuning | 0.943 | **0.962** | +0.019 |
| NFNet-F1 / full fine-tuning | 0.951 | 0.944 | −0.007 |
| ViT-B/16 / full fine-tuning | 0.954 | 0.958 | +0.004 |

- The scratch CNN and AlexNet lose 2.5–3.6 F1 points when the context is hidden: part of their score came from
  the image source.
- ConvNeXtV2-T gains 1.9 points and becomes the best model (0.962); ViT-B/16 and NFNet-F1 barely change (within
  the run-to-run noise of ~0.006).
- Without the bias, the architecture matters: the pretrained models span 0.910–0.962 (0.011 on full images), and
  the gain of transfer learning over the scratch CNN grows from +0.038 to +0.071.
- Poor → Satisfactory remains the main error (15–36 % of the Poor roads).

On Colab: [`notebooks/04_road_only_colab.ipynb`](notebooks/04_road_only_colab.ipynb). In the demo app the
**Road only** option (on by default) shows what the models see; it uses the road-trained runs placed in
`models_road/`, or the full-image models applied to the road region if there are none.

## Training setup (identical for all models)

All runs use [`configs/base.yaml`](configs/base.yaml); only the model and the strategy change.

> **The results shown in this README, in `results/` and in the report come from the former protocol** (at most
> 30 epochs, early stopping with patience 7). The 50-epoch runs go to separate folders (`runs_e50/`,
> `results/e50/`) and will replace them once trained. Former protocol: `--epochs 30 --patience 7`.

| Setting | Value |
|---|---|
| Input | 224 × 224 RGB, ImageNet normalisation (mean 0.485/0.456/0.406, std 0.229/0.224/0.225) |
| Augmentation (train only) | resize to 255 + random crop 224, horizontal flip, affine (scale 0.9–1.1, shift ±5 %, rotation ±10°, p=0.5), brightness/contrast ±0.2 (p=0.5), hue/saturation/value (p=0.3), Gaussian blur (p=0.1) |
| Optimizer | AdamW, weight decay 0.05 |
| Learning rate | 1e-3 for the new classification head (and for the whole scratch CNN); 1e-5 for unfrozen pretrained layers (discriminative LR) |
| Schedule | 2 warm-up epochs, then cosine decay (per step) |
| Batch size | 32 (NFNet-F1: 16 × 2 gradient-accumulation steps = effective 32) |
| Epochs | **50 for every model, no early stopping**; the checkpoint with the lowest validation loss is evaluated |
| Loss | cross-entropy with inverse-frequency class weights (computed on the training split) and label smoothing 0.1 |
| Precision | automatic mixed precision (FP16) on GPU |
| Seed | 42 (split, folds, initialisation, data order) |
| Validation | fixed stratified split 70/15/15 (test set used once per run, with the best checkpoint) + stratified 5-fold cross-validation |

Strategies (trainable layers, see `src/models/factory.py`): feature extraction = new classification layer only;
partial fine-tuning = last backbone stage + head (AlexNet: conv4–conv5 + classifier; ViT: last 4 blocks);
full fine-tuning = all layers.

## Computing environment

- Google Colab, NVIDIA **Tesla T4** GPU (16 GB), one GPU per run (the GPU name is stored in every `metrics.json`).
- Exact software versions: [`env/environment.md`](env/environment.md) and
  [`env/requirements-lock.txt`](env/requirements-lock.txt) (`pip install -r env/requirements-lock.txt`).
  Each run also stores the Python/library/CUDA versions it used in its `config.json` (`environment` field).
- Pretrained weights: torchvision (AlexNet `IMAGENET1K_V1`) and timm
  (`convnextv2_tiny.fcmae_ft_in22k_in1k`, `dm_nfnet_f1.dm_in1k`, `vit_base_patch16_224.augreg2_in21k_ft_in1k`).

## Reproducibility

- Fixed seed (42) for splitting, cross-validation folds and training.
- Corrupted images and exact duplicates (MD5) are removed **before** splitting, to avoid train/test leakage;
  the split and fold CSVs are versioned (`data/splits/`) and checked to be disjoint.
- All models share the same training conditions (`configs/base.yaml`).
- GPU training is not bit-for-bit deterministic: AlexNet was trained 3 times with the same seed to measure the
  run-to-run variation (reported as mean ± std in `results/global_results.md`).
- Experiments are tracked with MLflow (`mlflow.db` + artifacts on the project Google Drive) and every run folder
  keeps its config, history, curves, metrics and predictions.
- **Model checkpoints:** the trained weights (`best.pt` of every run: about 5 GB for the main runs, 3 GB for the cross-validation) are too large for
  GitHub; they are stored on the project Google Drive in `road-damage-tl/runs/<model>__<strategy>__<timestamp>/`
  (cross-validation: `runs_cv/fold<k>/`). They can be reloaded with `src.explain.gradcam` / `create_model`.

## Team

| Member | Main responsibilities |
|---|---|
| Student 1 | Training pipeline, ConvNeXtV2, transfer-learning strategies, MLflow, coordination |
| Student 2 | EDA, cleaning, preprocessing & augmentation, CNN from scratch, AlexNet |
| Student 3 | ViT-Base/16, NFNet-F1, computational cost measurements, hyperparameter study |
| Student 4 | Evaluation metrics, Grad-CAM, figures, comparative analysis, paper integration |

See [`docs/team_and_planning.md`](docs/team_and_planning.md) for the detailed plan.
