"""Tests du moteur d'inference : equivalence avec l'implementation de reference
(boucle Python d'origine) et integration avec un vrai modele ONNX synthetique."""

import io
import statistics
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.inference import CLASSES, YOLOInference, load_model_info
from src.utils.synthetic import make_fake_onnx


# ── Implementation de reference (code d'origine, boucle Python) ──────────────
def _iou(b1, b2):
    x1, y1 = max(b1["x1"], b2["x1"]), max(b1["y1"], b2["y1"])
    x2, y2 = min(b1["x2"], b2["x2"]), min(b1["y2"], b2["y2"])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (b1["x2"] - b1["x1"]) * (b1["y2"] - b1["y1"])
    a2 = (b2["x2"] - b2["x1"]) * (b2["y2"] - b2["y1"])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def reference_postprocess(output, orig_w, orig_h, size, conf, iou):
    preds = output[0].squeeze(0).T
    dets = []
    for pred in preds:
        cx, cy, w, h = pred[:4]
        scores = pred[4:]
        cid = int(np.argmax(scores))
        c = float(scores[cid])
        if c < conf:
            continue
        dets.append(
            {
                "label": CLASSES[cid],
                "confidence": round(c, 4),
                "bbox": {
                    "x1": round(float((cx - w / 2) / size * orig_w), 2),
                    "y1": round(float((cy - h / 2) / size * orig_h), 2),
                    "x2": round(float((cx + w / 2) / size * orig_w), 2),
                    "y2": round(float((cy + h / 2) / size * orig_h), 2),
                },
            }
        )
    dets = sorted(dets, key=lambda d: d["confidence"], reverse=True)
    kept = []
    while dets:
        best = dets.pop(0)
        kept.append(best)
        dets = [d for d in dets if _iou(best["bbox"], d["bbox"]) < iou]
    return kept


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory):
    return make_fake_onnx(tmp_path_factory.mktemp("onnx") / "fake.onnx")


@pytest.fixture(scope="module")
def engine(onnx_path):
    return YOLOInference(str(onnx_path), input_size=416)


def _random_output(seed, anchors=3549, nc=26):
    rng = np.random.default_rng(seed)
    out = np.zeros((1, 4 + nc, anchors), dtype=np.float32)
    out[0, 0] = rng.uniform(40, 376, anchors)  # cx
    out[0, 1] = rng.uniform(40, 376, anchors)  # cy
    out[0, 2] = rng.uniform(20, 150, anchors)  # w
    out[0, 3] = rng.uniform(20, 150, anchors)  # h
    out[0, 4:] = rng.uniform(0, 1, (nc, anchors)) ** 6  # scores plutot faibles
    return [out]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("conf,iou", [(0.25, 0.45), (0.5, 0.3), (0.1, 0.7)])
def test_vectorised_postprocess_matches_reference(engine, seed, conf, iou):
    out = _random_output(seed)
    expected = reference_postprocess(out, 640, 480, 416, conf, iou)
    got = engine.postprocess(out, 640, 480, conf=conf, iou=iou)
    assert len(got) == len(expected) > 0
    for g, e in zip(got, expected):
        assert g["label"] == e["label"] and g["confidence"] == e["confidence"]
        # l'ordre des operations flottantes differe : ecart <= 0.01 px apres arrondi
        for k in ("x1", "y1", "x2", "y2"):
            assert g["bbox"][k] == pytest.approx(e["bbox"][k], abs=0.011)


def test_postprocess_empty_when_nothing_above_threshold(engine):
    out = _random_output(0)
    assert engine.postprocess(out, 416, 416, conf=1.0001) == []


def test_predict_returns_scaled_box_and_stats(engine):
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (200, 200, 200)).save(buf, format="PNG")
    dets, ms, stats = engine.predict(buf.getvalue())
    assert len(dets) == 1 and dets[0]["label"] == "A"
    assert dets[0]["confidence"] == 0.93
    box = dets[0]["bbox"]
    # boite factice : centre (208, 208), 124.8 x 166.4 px dans l'espace 416
    assert box["x1"] == pytest.approx((208 - 62.4) * 640 / 416, abs=0.02)
    assert box["y2"] == pytest.approx((208 + 83.2) * 480 / 416, abs=0.02)
    assert stats == {"brightness": pytest.approx(200 / 255, abs=1e-3), "width": 640, "height": 480}
    assert ms >= 0


def test_thresholds_are_per_request_and_do_not_mutate_engine(engine):
    buf = io.BytesIO()
    Image.new("RGB", (100, 100)).save(buf, format="PNG")
    data = buf.getvalue()
    assert engine.predict(data, conf=0.99)[0] == []  # 0.93 < 0.99
    assert len(engine.predict(data, conf=0.5)[0]) == 1
    assert engine.conf_threshold == 0.25  # inchange


def test_load_model_info_defaults_and_override(tmp_path):
    assert load_model_info(None)["model_version"]
    assert load_model_info(str(tmp_path / "missing.json"))["map50"] == 0.945
    f = tmp_path / "info.json"
    f.write_text('{"model_version": "sign-language-yolov8:v7", "map50": 0.96}')
    info = load_model_info(str(f))
    assert info["model_version"] == "sign-language-yolov8:v7" and info["map50"] == 0.96
    f.write_text("{not json")
    assert load_model_info(str(f))["map50"] == 0.945


# ── Integration de l'API avec un vrai modele ONNX ───────────────────────────
def _png(w=416, h=416):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (90, 120, 150)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def api(monkeypatch, engine, tmp_path):
    from app import monitoring as mon

    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setattr(main, "prediction_logger", mon.PredictionLogger(str(tmp_path / "p.jsonl")))
    return TestClient(main.app)


def test_api_end_to_end_payload(api):
    r = api.post("/predict?conf=0.5", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["detections"][0]["label"] == "A"
    assert set(body["detections"][0]["bbox"]) == {"x1", "y1", "x2", "y2"}
    assert body["inference_time_ms"] >= 0 and body["model_version"]


def test_api_visualize_returns_decodable_jpeg(api):
    r = api.post("/predict/visualize", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200
    img = Image.open(io.BytesIO(r.content))
    assert img.format == "JPEG" and img.size == (416, 416)


def test_api_latency_budget(api):
    """ENF-01 : latence d'inference < 100 ms ; bout-en-bout raisonnable en CI."""
    data = _png()
    api.post("/predict", files={"file": ("a.png", data, "image/png")})  # chauffe
    totals, server = [], []
    for _ in range(20):
        t0 = time.perf_counter()
        r = api.post("/predict", files={"file": ("a.png", data, "image/png")})
        totals.append((time.perf_counter() - t0) * 1000)
        server.append(r.json()["inference_time_ms"])
    assert statistics.median(server) < 100
    assert statistics.median(totals) < 500


def test_api_corrupted_image_returns_400(api):
    r = api.post("/predict", files={"file": ("bad.jpg", b"this is not a jpeg", "image/jpeg")})
    assert r.status_code == 400
    r = api.post("/predict/visualize", files={"file": ("bad.png", b"\x89PNG-broken", "image/png")})
    assert r.status_code == 400
