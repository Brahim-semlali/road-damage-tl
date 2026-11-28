"""Export a trained run to ONNX and check it against PyTorch.

    python -m src.export_onnx --run models/vit_b16__full_finetune__20261128-011640 --out exports/vit_b16.onnx

Input ``image``: float32 (batch, 3, H, W), ImageNet-normalised (same as ``eval_transforms``);
output ``logits`` (batch, n_classes). The script prints the largest difference between the PyTorch
and ONNX Runtime softmax outputs on a random input.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from app.inference import load_run


def export(run: Path, out: Path, opset: int = 17) -> float:
    m = load_run(run)
    out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.randn(2, 3, m.image_size, m.image_size)
    torch.onnx.export(m.net, x, str(out), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=opset, dynamo=False)
    with torch.no_grad():
        ref = m.net(x).softmax(1).numpy()
    logits = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    got = np.exp(logits - logits.max(1, keepdims=True))
    got /= got.sum(1, keepdims=True)
    return float(np.abs(ref - got).max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, nargs="+", required=True, help="one or several run folders")
    ap.add_argument("--out", type=Path, default=None, help="output file (single run) — default exports/<model>.onnx")
    args = ap.parse_args()
    for run in args.run:
        out = args.out if args.out and len(args.run) == 1 else Path("exports") / f"{run.name.split('__')[0]}.onnx"
        diff = export(run, out)
        print(f"{out}  ({out.stat().st_size / 1e6:.0f} MB)  max |PyTorch - ONNX| softmax = {diff:.2e}")


if __name__ == "__main__":
    main()
