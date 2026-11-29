"""Fonctions pures du pipeline ML (sans ultralytics) : metriques, benchmark ONNX, reference de drift."""

from types import SimpleNamespace

import numpy as np

from src.models.evaluate import benchmark_onnx, extract_detection_metrics
from src.models.train import flatten, sanitize_metric
from src.utils.synthetic import make_fake_onnx, make_yolo_dataset


def test_flatten_and_sanitize():
    assert flatten({"a": {"b": 1}, "c": 2}) == {"a.b": 1, "c": 2}
    assert sanitize_metric("metrics/mAP50(B)") == "metrics/mAP50B"


def test_extract_detection_metrics():
    res = SimpleNamespace(
        results_dict={
            "metrics/mAP50(B)": 0.9,
            "metrics/mAP50-95(B)": 0.6,
            "metrics/precision(B)": 0.8,
            "metrics/recall(B)": 0.8,
        },
        names={0: "A", 1: "B"},
        box=SimpleNamespace(ap_class_index=np.array([0, 1]), ap50=np.array([0.95, 0.85])),
    )
    m = extract_detection_metrics(res)
    assert m["map50"] == 0.9 and m["f1"] == 0.8
    assert m["per_class_map50"] == {"A": 0.95, "B": 0.85}


def test_benchmark_builds_latency_and_drift_reference(tmp_path):
    onnx = make_fake_onnx(tmp_path / "m.onnx", nc=3, input_size=64, anchors=100)
    yaml_path = make_yolo_dataset(tmp_path / "d", size=64)
    images = sorted((tmp_path / "d" / "test" / "images").glob("*.jpg"))
    latency, ref = benchmark_onnx(onnx, images, imgsz=64, conf=0.25, iou=0.45, bench_runs=5, ref_max=10)
    assert yaml_path.exists()
    assert latency["latency_source"] == "test_images" and latency["latency_ms_p95"] > 0
    assert ref["n_images"] == 3 and len(ref["brightness"]) == 3
    assert ref["no_detection_rate"] == 0.0 and ref["label_counts"] == {"A": 3}


def test_benchmark_without_images_falls_back_to_synthetic(tmp_path):
    onnx = make_fake_onnx(tmp_path / "m.onnx", nc=3, input_size=64, anchors=100)
    latency, ref = benchmark_onnx(onnx, [], imgsz=64, conf=0.25, iou=0.45, bench_runs=3, ref_max=10)
    assert latency["latency_source"] == "synthetic" and ref["n_images"] == 0
