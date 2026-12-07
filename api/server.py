"""HTTP API used by the mobile app (mobile/): the same models and explanations as the Streamlit demo.

    python -m api.server            # http://0.0.0.0:8000, reachable from a phone on the same Wi-Fi

Endpoints: GET /health, POST /predict (one model), POST /compare (all models). Images are sent as multipart
`image`; Grad-CAM overlays and the road-only view come back as base64 JPEG.
"""
from __future__ import annotations

import argparse
import base64
import io
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from app.inference import best_model, discover_runs, load_run, predict, to_rgb
from app.interpret import interpret_comparison, interpret_prediction
from src.compare import MODEL_NAMES, STRATEGY_NAMES
from src.data.road_mask import RoadSegmenter, road_only as road_view_of

ROOT = Path(__file__).resolve().parents[1]
MAX_SIDE = 1600          # photos are reduced to this size before anything else (phone photos are 12+ MP)


class ImageJson(BaseModel):
    image_b64: str                 # JPEG/PNG bytes in base64 (a data: URL prefix is accepted)
    model: str | None = None
    road_only: bool = True


def _b64(rgb: np.ndarray, side: int = 640) -> str:
    im = Image.fromarray(rgb)
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def _label(model: str, run: Path) -> str:
    strategy = run.name.split("__")[1]
    name = MODEL_NAMES.get(model, model)
    return name if strategy == "from_scratch" else f"{name} ({STRATEGY_NAMES.get(strategy, strategy).lower()})"


def _road_line(view) -> str:
    if view.fallback:
        return (f"Little road found ({view.road_fraction:.0%} of the pixels, close-up photo?): "
                "the models see the bottom half of the image.")
    return (f"The models only see the road region ({view.road_fraction:.0%} of the pixels are road); "
            "sky, buildings and roadside are hidden.")


def create_app(models_dir: Path = ROOT / "models", road_dir: Path = ROOT / "models_road",
               results_dir: Path = ROOT / "results", segmenter=None) -> FastAPI:
    api = FastAPI(title="Road damage classification API")
    api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    cache: dict[str, object] = {}
    lock = threading.Lock()
    seg = {"fn": segmenter}

    def runs(road: bool) -> dict[str, Path]:
        return discover_runs(road_dir) if road else discover_runs(models_dir)

    def mode(road_only: bool) -> tuple[bool, dict[str, Path]]:
        """Road-trained models when asked and available, else the full-image models."""
        if road_only and runs(True):
            return True, runs(True)
        return False, runs(False)

    def default(road: bool) -> str | None:
        r = runs(road)
        return best_model(list(r), results_dir / ("road" if road else "") / "global_results.csv") if r else None

    def model(run: Path):
        if str(run) not in cache:
            cache[str(run)] = load_run(run)
        return cache[str(run)]

    def read_image(data: bytes) -> np.ndarray:
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception:
            raise HTTPException(400, "The file is not a readable image.")
        rgb = to_rgb(im)
        if max(rgb.shape[:2]) > MAX_SIDE:
            small = Image.fromarray(rgb)
            small.thumbnail((MAX_SIDE, MAX_SIDE))
            rgb = np.asarray(small)
        return rgb

    def prepare(rgb: np.ndarray, road_only: bool):
        if not road_only:
            return rgb, None
        if seg["fn"] is None:
            seg["fn"] = RoadSegmenter(device="cpu")
        view = road_view_of(rgb, seg["fn"])
        return view.image, view

    def run_one(run: Path, inp: np.ndarray, view):
        p = predict(model(run), inp)
        if view is not None:
            p.road_focus = None          # the input is already the road: the lower-half ratio does not apply
        return p

    def entry(key: str, run: Path, p) -> dict:
        return {"model": key, "model_label": _label(key, run), "label": p.label,
                "confidence": p.probs[p.label], "probs": p.probs, "ms": p.ms, "overlay": _b64(p.overlay),
                "road_focus": p.road_focus}

    def road_fields(inp: np.ndarray, view) -> dict:
        """Road-only view and its numbers (the app writes its own FR/EN text from them)."""
        return {"road_view": _b64(inp) if view is not None else None,
                "road_fraction": view.road_fraction if view is not None else None,
                "fallback": view.fallback if view is not None else None}

    @api.get("/health")
    def health():
        out = {}
        for name, road in (("road", True), ("full", False)):
            out[name] = [{"key": k, "label": _label(k, r)} for k, r in runs(road).items()]
        return {"status": "ok", "models": out, "default": {"road": default(True), "full": default(False)}}

    def decode_b64(text: str) -> bytes:
        try:
            return base64.b64decode(text.split(",", 1)[-1], validate=True)   # accepts a data: URL too
        except Exception:
            raise HTTPException(400, "image_b64 is not valid base64.")

    @api.post("/predict")
    def predict_multipart(image: UploadFile = File(...), model_key: str | None = Form(None, alias="model"),
                          road_only: bool = Form(True)):
        return predict_one(read_image(image.file.read()), model_key, road_only)

    @api.post("/predict-json")
    def predict_json(body: ImageJson):
        """Same as /predict with the photo as base64 JSON (used by the phone app: Expo's fetch cannot send
        React Native's {uri, name, type} file parts)."""
        return predict_one(read_image(decode_b64(body.image_b64)), body.model, body.road_only)

    @api.post("/compare")
    def compare_multipart(image: UploadFile = File(...), road_only: bool = Form(True)):
        return compare(read_image(image.file.read()), road_only)

    @api.post("/compare-json")
    def compare_json(body: ImageJson):
        return compare(read_image(decode_b64(body.image_b64)), body.road_only)

    def predict_one(rgb: np.ndarray, model_key: str | None, road_only: bool):
        road, available = mode(road_only)
        key = model_key or default(road)
        if key not in available:
            raise HTTPException(404, f"Model '{key}' is not available.")
        with lock:
            inp, view = prepare(rgb, road_only)
            p = run_one(available[key], inp, view)
        lines = interpret_prediction(p) + ([_road_line(view)] if view is not None else [])
        return entry(key, available[key], p) | {
            "road_only": road_only, "road_trained": road, "interpretation": lines} | road_fields(inp, view)

    def compare(rgb: np.ndarray, road_only: bool):
        road, available = mode(road_only)
        if not available:
            raise HTTPException(404, "No trained model found on the server.")
        with lock:
            inp, view = prepare(rgb, road_only)
            preds = {k: run_one(r, inp, view) for k, r in available.items()}
        named = {MODEL_NAMES.get(k, k): p for k, p in preds.items()}
        lines = interpret_comparison(named) + ([_road_line(view)] if view is not None else [])
        return {"road_only": road_only, "road_trained": road, "interpretation": lines,
                "predictions": [entry(k, available[k], p) for k, p in preds.items()]} | road_fields(inp, view)

    return api


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser(description="Road damage API for the mobile app")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run(create_app(), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
