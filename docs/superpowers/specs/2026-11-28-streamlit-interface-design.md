# Streamlit demo interface — design

Date: 2026-11-28 · Status: proposed

## Intent
A local demo app to present and defend the project to the supervisor (meetings, final defence).
It covers the optional item of the assignment ("Streamlit application and ONNX export").
Success = in a live demo, one photo gives the predicted road condition, its probabilities and a
Grad-CAM explanation, and the whole comparison of the study can be shown without opening notebooks.

- **Goals:** classify an uploaded photo with any of the 5 trained models; compare the 5 models on the
  same photo; show the final results (global table, CV, ROC, confusions, cost, bias warning).
- **Non-goals:** training from the app, public hosting, user accounts, a mobile app.
- **Anti-goals:** showing any number not produced by the experiments (all figures/tables are read
  from `results/`); hiding the dataset bias (the warning stays visible).

## Constraints
- Runs on a Windows laptop **without GPU** and **offline** during the defence (CPU inference).
- Checkpoints (`best.pt`) are not in Git (~1.2 GB for the 5 best runs); they are downloaded once from
  Drive into a git-ignored `models/` folder. The app must work with any subset of them (missing
  models are listed with how to get them) and the Results page needs none.
- The dataset is not on the laptop: a few test images (about 2 per class, small JPEGs) are versioned
  in `app/examples/` so the demo works without a photo at hand.
- Reuse the project code: `create_model`, `eval_transforms`, `target_layers`, `vit_reshape`; no
  duplicated preprocessing.

## Approaches
| | Trade-off |
|---|---|
| **A. Local Streamlit (chosen)** | Tool named in the assignment, reuses `src/` and pytorch-grad-cam directly, works offline. Only on a machine with the project installed. |
| B. Gradio on Hugging Face Spaces | Public link, but needs an account, public weights and more setup; not the tool named in the assignment. |
| C. Static web page + ONNX | Very light, but Grad-CAM is impractical in the browser, so the explanation part is lost. |

The user picked A. ONNX export is added as a separate small script (bonus), not used by the app.

## Design
```
app/
  streamlit_app.py      entry point + sidebar (page choice, model folder status)
  inference.py          load a run (config.json + best.pt), cached; predict(); gradcam()
  examples/             ~8 versioned test images
models/<model>__<strategy>/{config.json, best.pt}   (git-ignored, from Drive)
src/export_onnx.py      bonus: best.pt -> .onnx + check that outputs match PyTorch
```
1. **Diagnostic** — upload a photo or choose an example; choose a model (default: ViT-B/16, the best
   F1; AlexNet as the light option). Shows: predicted class, probability bar chart for the 4 classes,
   original image next to the Grad-CAM overlay, CPU inference time.
2. **Compare models** — the same image through every available model: one column per model with
   prediction, confidence, Grad-CAM and time, plus the parameter count from the results table.
3. **Results** — renders `results/global_results.md`, `results/cv/cv_results.md`, and the figures
   (ROC, confusion matrices, accuracy vs cost, CV per fold, Grad-CAM examples), with the bias
   warning from the EDA/Grad-CAM analysis.

- Models loaded once with `st.cache_resource`; CPU, eval mode, no AMP.
- The 5 runs used are the best strategy per model (as in `results/runs_used.csv`): scratch/from
  scratch, AlexNet/partial FT, ConvNeXtV2/full FT, NFNet-F1/full FT, ViT-B/16/full FT.
- Interface language: English, like the repository and the paper (labels are short).
- README: "Demo app" section (install, download the checkpoints, `streamlit run app/streamlit_app.py`).
- Tests: a small pytest on `inference.py` with a randomly initialised scratch CNN (no checkpoint
  needed): output shape, probabilities sum to 1, Grad-CAM map has the image size.

## Left to the builder
Exact layout/styling, example image choice, how the Drive download is explained (a short notebook
cell that zips the 5 run folders without `predictions.npz` is acceptable).
