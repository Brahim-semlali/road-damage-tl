from src.export_onnx import export
from tests.test_inference import make_run


def test_export_matches_pytorch(tmp_path):
    run = make_run(tmp_path)
    out = tmp_path / "exports" / "scratch.onnx"
    diff = export(run, out)
    assert out.exists()
    assert diff < 1e-4
