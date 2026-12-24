"""Training script on a tiny generated dataset (scratch CNN, CPU): fixed duration, early stopping, resume."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

import src.train as train
from src.data.dataset import CLASSES


@pytest.fixture
def run(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    splits = tmp_path / "splits"
    splits.mkdir()
    for split, n in [("train", 2), ("val", 1), ("test", 1)]:
        rows = []
        for c in CLASSES:
            for i in range(n):
                p = f"{split}_{c}_{i}.png"
                Image.fromarray(rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)).save(tmp_path / p)
                rows.append({"path": p, "label": c})
        pd.DataFrame(rows).to_csv(splits / f"{split}.csv", index=False)
    cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
    cfg["data"].update(splits_dir=str(splits), image_size=32, num_workers=0)
    cfg["train"].update(epochs=4, batch_size=4, warmup_epochs=1)
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(train, "setup_mlflow", lambda *a: None)

    def go(*args, out="runs"):
        """Run the training CLI and return the newest run folder."""
        base = ["--config", str(tmp_path / "cfg.yaml"), "--model", "scratch_cnn", "--out", str(tmp_path / out)]
        argv = list(args) if "--resume" in args else base + list(args)
        monkeypatch.setattr("sys.argv", ["train", *argv, "--data-root", str(tmp_path)])
        train.main()
        return max((tmp_path / out).iterdir())
    go.root = tmp_path
    return go


def worse_after_first_epoch(monkeypatch):
    """Validation loss: 1.0 at the first epoch, then 2.0 forever (never improves again)."""
    real, calls = train.predict, []

    def fake(*a, **k):
        loss, y, p = real(*a, **k)
        calls.append(1)
        return (1.0 if len(calls) == 1 else 2.0), y, p
    monkeypatch.setattr(train, "predict", fake)


def test_early_stopping_uses_patience(run, monkeypatch):
    worse_after_first_epoch(monkeypatch)
    m = json.load(open(run("--patience", "2") / "metrics.json"))
    assert m["best_epoch"] == 1 and m["epochs_run"] == 3


def test_no_early_stopping_runs_every_epoch_and_keeps_best(run, monkeypatch):
    worse_after_first_epoch(monkeypatch)
    d = run("--no-early-stopping", "--patience", "1")
    m = json.load(open(d / "metrics.json"))
    assert m["epochs_run"] == 4 and m["best_epoch"] == 1
    best, last = torch.load(d / "best.pt"), torch.load(d / "last.pt")
    assert any(not torch.equal(best[k], last[k]) for k in best)      # two distinct checkpoints
    assert not (d / "resume.pt").exists()                             # large file removed at the end


def test_outputs_for_the_analysis(run):
    d = run("--seed", "7", "--epochs", "2")
    h = pd.read_csv(d / "history.csv")
    assert {"train_loss", "val_loss", "train_acc", "val_acc", "val_f1_macro", "lr", "lr_backbone"} <= set(h)
    m = json.load(open(d / "metrics.json"))
    assert m["seed"] == 7 and set(m["test_recall_per_class"]) == set(CLASSES)
    assert m["best_val_f1_macro"] == pytest.approx(h.val_f1_macro[m["best_epoch"] - 1])


def test_resume_continues_the_same_schedule(run, monkeypatch):
    whole = pd.read_csv(run("--no-early-stopping", out="whole") / "history.csv")

    real, calls = train.predict, []

    def interrupted(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*a, **k)
    monkeypatch.setattr(train, "predict", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run("--no-early-stopping")
    monkeypatch.setattr(train, "predict", real)
    d = next((run.root / "runs").iterdir())
    assert (d / "resume.pt").exists() and not (d / "metrics.json").exists()

    assert run("--resume", str(d)) == d
    h = pd.read_csv(d / "history.csv")
    assert h.epoch.tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(h.lr, whole.lr)                        # scheduler restored, not restarted
    assert json.load(open(d / "metrics.json"))["epochs_run"] == 4


def test_non_finite_loss_stops_the_run(run, monkeypatch):
    class Nan(torch.nn.CrossEntropyLoss):
        def forward(self, x, y):
            return super().forward(x, y) * float("nan")
    monkeypatch.setattr(train.nn, "CrossEntropyLoss", Nan)
    with pytest.raises(SystemExit, match="Non-finite"):
        run()
