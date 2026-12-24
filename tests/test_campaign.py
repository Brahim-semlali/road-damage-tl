import json

import pytest

from src.campaign import FULL, PILOT, best_strategies, command, find, jobs


def fake_run(root, model, strategy, stamp, seed=42, epochs=50, patience=0, done=True, val_f1=0.9, test_f1=0.9):
    d = root / f"{model}__{strategy}__{stamp}"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(
        {"model": model, "strategy": strategy, "seed": seed,
         "train": {"epochs": epochs, "early_stopping_patience": patience}}))
    if done:
        (d / "metrics.json").write_text(json.dumps({"best_val_f1_macro": val_f1, "test_f1_macro": test_f1}))
    else:
        (d / "resume.pt").write_bytes(b"x")
    return d


def test_stages():
    assert len(FULL) == 13 and len(PILOT) == 3 and set(PILOT) <= set(FULL)
    assert len(jobs("full", [42], {})) == 13
    chosen = {"alexnet": "full_finetune"}
    road = jobs("road", [42, 43, 44], chosen)
    assert len(road) == 15
    assert ("alexnet", "full_finetune", 43) in road and ("scratch_cnn", "from_scratch", 42) in road


def test_find_distinguishes_done_interrupted_and_other_settings(tmp_path):
    fake_run(tmp_path, "alexnet", "partial_finetune", "20270101-000000")
    cut = fake_run(tmp_path, "vit_b16", "full_finetune", "20270101-000001", done=False)
    want = dict(epochs=50, patience=0)
    assert find(tmp_path, "alexnet", "partial_finetune", 42, **want) == ("done", None)
    assert find(tmp_path, "alexnet", "partial_finetune", 43, **want) == ("new", None)
    assert find(tmp_path, "alexnet", "partial_finetune", 42, epochs=30, patience=0) == ("new", None)
    assert find(tmp_path, "vit_b16", "full_finetune", 42, **want) == ("resume", cut)


def test_strategy_is_chosen_on_validation_not_test(tmp_path):
    fake_run(tmp_path, "alexnet", "partial_finetune", "20270101-000000", val_f1=0.95, test_f1=0.90)
    fake_run(tmp_path, "alexnet", "full_finetune", "20270101-000001", val_f1=0.93, test_f1=0.99)
    fake_run(tmp_path, "alexnet", "feature_extraction", "20270101-000002", val_f1=0.90, test_f1=0.80)
    assert best_strategies(tmp_path) == {"alexnet": "partial_finetune"}


def test_strategy_needs_all_three(tmp_path):
    fake_run(tmp_path, "alexnet", "partial_finetune", "20270101-000000")
    assert best_strategies(tmp_path) == {}


@pytest.mark.parametrize("model,expected", [("vit_b16", ("32", "1")), ("nfnet_f1", ("16", "2"))])
def test_command_keeps_the_effective_batch(tmp_path, model, expected):
    c = command(model, "full_finetune", 42, tmp_path, "data/raw", epochs=50, patience=0)
    assert (c[c.index("--batch-size") + 1], c[c.index("--accum-steps") + 1]) == expected
    half = command(model, "full_finetune", 42, tmp_path, "data/raw", epochs=50, patience=0, divide_batch=2)
    assert int(half[half.index("--batch-size") + 1]) * int(half[half.index("--accum-steps") + 1]) == 32


def test_project_default_is_50_epochs_without_early_stopping():
    import yaml
    t = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))["train"]
    assert t["epochs"] == 50 and t["early_stopping_patience"] == 0
    for n in ("01_train_colab", "03_cross_validation_colab", "04_road_only_colab"):
        nb = json.load(open(f"notebooks/{n}.ipynb", encoding="utf-8"))
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        assert "EPOCHS = 50" in src and "--epochs {EPOCHS} --no-early-stopping" in src, n


def test_save_runs_copies_finished_runs_without_training_files(tmp_path):
    from src.utils.save_runs import save_runs
    done = fake_run(tmp_path / "local", "alexnet", "full_finetune", "20270101-000000")
    for f in ("best.pt", "last.pt", "resume.pt"):
        (done / f).write_bytes(b"x")
    fake_run(tmp_path / "local", "vit_b16", "full_finetune", "20270101-000001", done=False)
    drive = tmp_path / "drive"
    assert save_runs(tmp_path / "local", drive) == [drive / done.name]
    assert sorted(p.name for p in (drive / done.name).iterdir()) == ["best.pt", "config.json", "metrics.json"]
    assert save_runs(tmp_path / "local", drive) == []
