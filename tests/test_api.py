"""API and inspector on a tiny hand-built ONNX graph with the same inputs and outputs as the real model."""
import json

import cv2
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from onnx import TensorProto, helper  # noqa: E402


def fake_model(path):
    """score = max over pixels of the channel mean; map = channel mean (bright spots look 'defective')."""
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 256, 256])
    score = helper.make_tensor_value_info("score", TensorProto.FLOAT, [1])
    amap = helper.make_tensor_value_info("anomaly_map", TensorProto.FLOAT, [1, 1, 256, 256])
    nodes = [helper.make_node("ReduceMean", ["image"], ["anomaly_map"], axes=[1], keepdims=1),
             helper.make_node("ReduceMax", ["anomaly_map"], ["score"], keepdims=0)]
    graph = helper.make_graph(nodes, "fake", [image], [score, amap])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8        # what the torch exporter writes; older onnxruntime builds reject newer IR versions
    onnx.save(model, str(path))


def png(value: int, spot: bool = False) -> bytes:
    img = np.full((300, 300, 3), value, np.uint8)
    if spot:
        img[100:140, 200:240] = 255
    return cv2.imencode(".png", img)[1].tobytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    fake_model(tmp_path / "pcb1-int8.onnx")
    (tmp_path / "manifest.json").write_text(json.dumps({"pcb1": {"onnx": "pcb1-int8.onnx", "threshold": 1.0}}))
    from iad import api
    from iad.serve import Inspector
    monkeypatch.setattr(api, "inspector", Inspector(tmp_path))
    return TestClient(api.app)


def test_health_lists_categories(client):
    assert client.get("/health").json() == {"status": "ok", "categories": ["pcb1"]}


def test_inspect_decision_and_peak(client):
    good = client.post("/inspect/pcb1", files={"file": ("g.png", png(60))}).json()
    bad = client.post("/inspect/pcb1", files={"file": ("b.png", png(60, spot=True))}).json()
    assert good["defective"] is False and bad["defective"] is True
    assert bad["score"] > good["score"]
    assert 150 <= bad["peak"]["x"] <= 210 and 75 <= bad["peak"]["y"] <= 125      # the spot, at 256 x 256


def test_heatmap_png_and_errors(client):
    r = client.post("/heatmap/pcb1", files={"file": ("b.png", png(60, spot=True))})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.headers["x-defective"] == "true"
    assert client.post("/inspect/candle", files={"file": ("b.png", png(60))}).status_code == 404
    assert client.post("/inspect/pcb1", files={"file": ("x.txt", b"not an image")}).status_code == 400
