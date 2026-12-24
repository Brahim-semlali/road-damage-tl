"""Copy finished runs from the local disk to Google Drive, without the files only useful during training.

    python -m src.utils.save_runs /content/runs_tmp "<Drive>/runs_e50"

On Colab, trainings write to the local disk: resume.pt (up to 1.5 GB, rewritten after every epoch) and last.pt
would fill the Drive. Runs without metrics.json (interrupted, crashed) are not copied.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

LOCAL_ONLY = ("resume.pt", "resume.tmp", "last.pt")


def save_runs(src: Path, dst: Path) -> list[Path]:
    copied = []
    for m in sorted(src.glob("*/metrics.json")):
        target = dst / m.parent.name
        if (target / "metrics.json").exists():
            continue
        shutil.copytree(m.parent, target, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(*LOCAL_ONLY, "metrics.json"))
        shutil.copy2(m, target / "metrics.json")       # last: its presence means the copy is complete
        copied.append(target)
    return copied


if __name__ == "__main__":
    runs = save_runs(Path(sys.argv[1]), Path(sys.argv[2]))
    print("\n".join(f"Saved: {r}" for r in runs) or "No new finished run to save.")
