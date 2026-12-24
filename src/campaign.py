"""Run a set of trainings on a local GPU, one after the other. Safe to interrupt: run the same command again.

    python -m src.campaign check   # a few batches of every architecture: GPU memory, no crash (nothing kept)
    python -m src.campaign pilot   # 3 configurations: does a longer training help?
    python -m src.campaign full    # the 13 full-image configurations
    python -m src.campaign road --seeds 42 43 44    # best strategy of the 5 models on road-only images

Default: 50 epochs without early stopping. Control: --epochs 30. Former protocol: --epochs 30 --patience 7.
Runs go to <out>/e<epochs>[_p<patience>]/<full|road>/ so that different protocols are never averaged together
by src.compare. Finished runs are skipped, interrupted ones are resumed. --dry-run only prints the commands.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

MODELS = ["scratch_cnn", "alexnet", "convnextv2", "vit_b16", "nfnet_f1"]
STRATEGIES = ["feature_extraction", "partial_finetune", "full_finetune"]
FULL = [("scratch_cnn", "from_scratch")] + [(m, s) for m in MODELS[1:] for s in STRATEGIES]
# At 30 epochs, the first two were still improving at the end; ConvNeXtV2 is the best road-only model.
PILOT = [("alexnet", "partial_finetune"), ("scratch_cnn", "from_scratch"), ("convnextv2", "full_finetune")]
# Used for the road-only stage while the 3 strategies of a model are not all trained: the ones of November 2026.
FORMER_BEST = {"scratch_cnn": "from_scratch", "alexnet": "partial_finetune", "convnextv2": "full_finetune",
               "vit_b16": "full_finetune", "nfnet_f1": "full_finetune"}
BATCH = {"nfnet_f1": (16, 2)}       # (batch, accumulation); 32 x 1 otherwise. Always 32 effective.


def jobs(stage: str, seeds: list[int], chosen: dict[str, str]) -> list[tuple[str, str, int]]:
    configs = {"pilot": PILOT, "full": FULL,
               "road": [(m, chosen.get(m, FORMER_BEST[m])) for m in MODELS]}[stage]
    return [(m, s, seed) for seed in seeds for m, s in configs]


def find(folder: Path, model: str, strategy: str, seed: int, epochs: int, patience: int) -> tuple[str, Path | None]:
    """State of a training with exactly these settings: done, resume (+ its folder) or new."""
    cut = None
    for d in sorted(folder.glob(f"{model}__{strategy}__*")):
        try:
            c = json.load(open(d / "config.json"))
        except (OSError, ValueError):
            continue
        t = c["train"]
        if (c["seed"], t["epochs"], t["early_stopping_patience"]) != (seed, epochs, patience):
            continue
        if (d / "metrics.json").exists():
            return "done", None
        if (d / "resume.pt").exists():
            cut = d
    return ("resume", cut) if cut else ("new", None)


def best_strategies(folder: Path) -> dict[str, str]:
    """Best strategy per model on the VALIDATION macro F1 (never the test set), when its 3 strategies are trained."""
    rows = []
    for f in folder.glob("*/metrics.json"):
        model, strategy, _ = f.parent.name.split("__")
        rows.append((model, strategy, json.load(open(f)).get("best_val_f1_macro")))
    if not rows:
        return {}
    m = pd.DataFrame(rows, columns=["model", "strategy", "f1"]).dropna().groupby(["model", "strategy"]).f1.mean()
    return {model: g.droplevel(0).idxmax() for model, g in m.groupby(level=0) if len(g) == len(STRATEGIES)}


def command(model: str, strategy: str, seed: int, folder: Path, data_root: str, epochs: int, patience: int,
            divide_batch: int = 1, workers: int = 4) -> list[str]:
    bs, acc = BATCH.get(model, (32, 1))
    return [sys.executable, "-m", "src.train", "--model", model, "--strategy", strategy, "--seed", str(seed),
            "--epochs", str(epochs), "--patience", str(patience),
            "--batch-size", str(bs // divide_batch), "--accum-steps", str(acc * divide_batch),
            "--num-workers", str(workers), "--data-root", data_root, "--out", str(folder),
            "--tag", f"e{epochs}_s{seed}", "--mlflow-uri", "sqlite:///mlflow.db"]


def check(data_root: str, folder: Path, divide_batch: int, workers: int) -> bool:
    """Full fine-tuning (the heaviest strategy) of the 5 architectures on a few batches."""
    ok = True
    for model in MODELS:
        strategy = "from_scratch" if model == "scratch_cnn" else "full_finetune"
        before = set(folder.glob("*"))
        code = subprocess.run(command(model, strategy, 42, folder, data_root, 1, 0, divide_batch, workers)
                              + ["--max-batches", "8"], stdout=subprocess.DEVNULL).returncode
        new = set(folder.glob("*")) - before
        if code or not new:
            ok = False
            print(f"FAILED  {model}: see the error above (out of memory? retry with --divide-batch 2)")
            continue
        m = json.load(open(new.pop() / "metrics.json"))
        print(f"OK      {model:12s} peak GPU memory {m['peak_gpu_mem_mb'] / 1024:.1f} GB ({m['device']})")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "pilot", "full", "road"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=0, help="early stopping patience (0 = disabled)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--raw", default="data/raw", help="full images")
    ap.add_argument("--road", default="data/road", help="road-only images (src.data.make_road_images)")
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--divide-batch", type=int, default=1, choices=[1, 2, 4],
                    help="smaller batches with more accumulation when memory is short (32 effective)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    data_root = a.road if a.stage == "road" else a.raw
    if not a.dry_run:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("No CUDA GPU seen by PyTorch: check nvidia-smi and install the CUDA build of PyTorch "
                             "(docs/entrainement_gpu_local.md).")
        files = pd.concat(pd.read_csv(f"data/splits/{x}.csv") for x in ("train", "val", "test")).path
        missing = sum(not (Path(data_root) / f).exists() for f in files)
        if missing:
            raise SystemExit(f"{missing} of {len(files)} images missing in {data_root}.")
    if a.stage == "check":
        if a.dry_run:
            raise SystemExit("Nothing to print for check: run it without --dry-run.")
        sys.exit(0 if check(data_root, Path("debug_runs/check"), a.divide_batch, a.workers) else 1)

    base = a.out / (f"e{a.epochs}" + (f"_p{a.patience}" if a.patience else ""))
    folder = base / ("road" if a.stage == "road" else "full")
    chosen = best_strategies(base / "full") if a.stage == "road" else {}
    if a.stage == "road":
        for m in MODELS[1:]:
            print(f"{m}: {chosen.get(m, FORMER_BEST[m])}"
                  + (" (best on validation)" if m in chosen else " (former choice: 3 strategies not all trained)"))
    todo = jobs(a.stage, a.seeds, chosen)
    failed = []
    for i, (model, strategy, seed) in enumerate(todo, 1):
        state, cut = find(folder, model, strategy, seed, a.epochs, a.patience)
        print(f"[{i}/{len(todo)}] {model} / {strategy} / seed {seed}: {state}", flush=True)
        if state == "done":
            continue
        cmd = ([sys.executable, "-m", "src.train", "--resume", str(cut), "--data-root", data_root,
                "--num-workers", str(a.workers)] if state == "resume" else
               command(model, strategy, seed, folder, data_root, a.epochs, a.patience, a.divide_batch, a.workers))
        if a.dry_run:
            print("   " + " ".join(cmd[1:]))
        elif subprocess.run(cmd).returncode:
            failed.append(f"{model}/{strategy}/seed {seed}")      # keep going with the other configurations
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))
    if not a.dry_run:
        print(f"All done. Summary: python -m src.compare --runs {folder} --out results/{base.name}_{folder.name}")


if __name__ == "__main__":
    main()
