import base64
import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.server import create_app
from tests.test_inference import make_run
from tests.test_road_mask import FakeSegmenter


@pytest.fixture
def client(tmp_path):
    full, road, results = tmp_path / "models", tmp_path / "models_road", tmp_path / "results"
    make_run(full)
    make_run(road, stamp="20260303-000000")
    (results / "road").mkdir(parents=True)
    row = {"Model": ["CNN (scratch)"], "Strategy": ["From scratch"], "F1-score": [0.9]}
    pd.DataFrame(row).to_csv(results / "global_results.csv", index=False)
    pd.DataFrame(row).to_csv(results / "road" / "global_results.csv", index=False)
    return TestClient(create_app(full, road, results, segmenter=FakeSegmenter()))


def jpeg(w=320, h=240):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


def decodes(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64))).size[0] > 0


def test_health_lists_models_and_defaults(client):
    r = client.get("/health").json()
    assert r["status"] == "ok"
    assert [m["key"] for m in r["models"]["road"]] == ["scratch_cnn"]
    assert [m["key"] for m in r["models"]["full"]] == ["scratch_cnn"]
    assert r["default"] == {"road": "scratch_cnn", "full": "scratch_cnn"}


@pytest.mark.parametrize("road_only", ["true", "false"])
def test_predict(client, road_only):
    r = client.post("/predict", files={"image": ("road.jpg", jpeg(), "image/jpeg")},
                    data={"road_only": road_only})
    assert r.status_code == 200
    j = r.json()
    assert j["label"] in j["probs"] and abs(sum(j["probs"].values()) - 1) < 1e-4
    assert j["model"] == "scratch_cnn" and j["interpretation"]
    assert decodes(j["overlay"])
    if road_only == "true":
        assert decodes(j["road_view"]) and 0.49 < j["road_fraction"] < 0.51
        assert j["fallback"] is False and j["road_focus"] is None     # focus ratio does not apply to the road view
    else:
        assert j["road_view"] is None and j["fallback"] is None
        assert 0 <= j["road_focus"] <= 1                               # structured data for the app's own text


def test_compare(client):
    r = client.post("/compare", files={"image": ("road.jpg", jpeg(), "image/jpeg")}, data={"road_only": "true"})
    assert r.status_code == 200
    j = r.json()
    assert len(j["predictions"]) == 1 and j["interpretation"]
    assert decodes(j["predictions"][0]["overlay"])


def test_json_base64_endpoints(client):
    b64 = base64.b64encode(jpeg()).decode()
    r = client.post("/predict-json", json={"image_b64": b64, "road_only": True})
    assert r.status_code == 200 and decodes(r.json()["overlay"]) and r.json()["road_view"]
    r = client.post("/compare-json", json={"image_b64": "data:image/jpeg;base64," + b64, "road_only": False})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 1
    assert client.post("/predict-json", json={"image_b64": "@@@"}).status_code == 400


def test_bad_image_and_unknown_model(client):
    r = client.post("/predict", files={"image": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400
    r = client.post("/predict", files={"image": ("road.jpg", jpeg(), "image/jpeg")}, data={"model": "nope"})
    assert r.status_code == 404
