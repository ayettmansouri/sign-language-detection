import io
import json

import numpy as np
from PIL import Image

import app.main as main
from app import monitoring as mon


def _image() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


def _post(client, url="/predict"):
    return client.post(url, files={"file": ("t.jpg", _image(), "image/jpeg")})


def test_prediction_is_logged_without_image(client, prediction_log):
    assert _post(client).status_code == 200
    lines = prediction_log.read_text().strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["top_label"] == "A"
    assert entry["top_confidence"] == 0.9
    assert entry["n_detections"] == 1
    assert entry["brightness"] == 0.5
    assert entry["endpoint"] == "/predict"
    # ENF-07 : aucune donnee d'image dans le journal
    assert not {"image", "file", "bytes", "content"} & set(entry)


def test_metrics_endpoint_exposes_prometheus_metrics(client):
    _post(client)
    body = client.get("/metrics").text
    for name in (
        "asl_requests_total",
        "asl_inference_seconds_bucket",
        "asl_top_confidence_bucket",
        "asl_predictions_total",
    ):
        assert name in body
    assert 'endpoint="/predict"' in body


def test_no_detection_is_counted(client, monkeypatch):
    class Empty:
        def predict(self, image_bytes, conf=None, iou=None):
            return [], 5.0, {"brightness": 0.4, "width": 64, "height": 64}

    monkeypatch.setattr(main, "engine", Empty())
    before = mon.NO_DETECTION._value.get()
    _post(client)
    assert mon.NO_DETECTION._value.get() == before + 1


def test_prediction_logger_survives_unwritable_path():
    logger = mon.PredictionLogger("/proc/definitely/not/writable/p.jsonl")
    entry = logger.record(
        request_id="r",
        endpoint="/predict",
        model_version="v",
        detections=[],
        inference_ms=1.0,
        stats={},
        conf_threshold=0.25,
    )
    assert entry["n_detections"] == 0 and entry["top_label"] is None


def test_json_formatter_outputs_valid_json():
    import logging

    record = logging.LogRecord("asl", logging.INFO, __file__, 1, "hello", None, None)
    record.extra_fields = {"request_id": "x"}
    data = json.loads(mon.JsonFormatter().format(record))
    assert data["message"] == "hello" and data["request_id"] == "x"
    assert data["level"] == "INFO"
