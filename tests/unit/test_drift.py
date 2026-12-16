"""Detection de drift : PSI, KS, statuts, journal, rapports, exporteur Prometheus."""

import json

import numpy as np
from prometheus_client import CollectorRegistry

from src.monitoring import drift
from src.monitoring.exporter import DriftMetrics

CFG = {
    "min_samples": 100,
    "psi_threshold": 0.2,
    "ks_pvalue": 0.01,
    "min_mean_confidence": 0.5,
    "max_no_detection_increase": 0.2,
}
RNG = np.random.default_rng(0)


def make_reference(n=500):
    return {
        "brightness": RNG.normal(0.5, 0.08, n).tolist(),
        "top_confidence": np.clip(RNG.normal(0.85, 0.07, n), 0, 1).tolist(),
        "no_detection_rate": 0.02,
        "label_counts": {"A": 10, "B": 10},
    }


def make_entries(n=300, brightness=0.5, conf=0.85, no_det=0.0):
    out = []
    for i in range(n):
        has = RNG.random() >= no_det
        out.append(
            {
                "brightness": float(RNG.normal(brightness, 0.08)),
                "top_confidence": float(np.clip(RNG.normal(conf, 0.07), 0, 1)) if has else None,
                "n_detections": 1 if has else 0,
                "top_label": "A" if has else None,
                "inference_ms": 10.0,
            }
        )
    return out


def test_psi_identical_is_near_zero_and_shift_is_large():
    a = RNG.normal(0, 1, 2000)
    assert drift.psi(a, a) < 0.01
    assert drift.psi(a, a + 2) > 0.2
    assert np.isnan(drift.psi([], [1, 2]))


def test_psi_constant_reference():
    assert drift.psi([1.0] * 50, [1.0] * 50) == 0.0


def test_no_reference_and_insufficient_data():
    assert drift.compute_drift(None, make_entries(), CFG)["status"] == "no_reference"
    assert drift.compute_drift(make_reference(), make_entries(10), CFG)["status"] == "insufficient_data"


def test_stable_production_is_ok():
    r = drift.compute_drift(make_reference(), make_entries(), CFG)
    assert r["status"] == "ok" and not r["drift_detected"], r["alerts"]


def test_brightness_shift_triggers_drift():
    r = drift.compute_drift(make_reference(), make_entries(brightness=0.2), CFG)
    assert r["status"] == "drift" and r["retrain_recommended"]
    assert r["features"]["brightness"]["drifted"]


def test_low_confidence_and_no_detection_alerts():
    r = drift.compute_drift(make_reference(), make_entries(conf=0.3, no_det=0.5), CFG)
    text = " ".join(r["alerts"])
    assert "confiance moyenne faible" in text
    assert "aucune detection" in text


def test_read_log_skips_corrupt_lines_and_rotations(tmp_path):
    log = tmp_path / "predictions.jsonl"
    (tmp_path / "predictions.jsonl.1").write_text('{"a": 1}\n{"a": 2}\n')
    log.write_text('{"a": 3}\nnot json\n\n{"a": 4}\n[1,2]\n')
    entries = drift.read_prediction_log(log)
    assert [e["a"] for e in entries] == [1, 2, 3, 4]
    assert [e["a"] for e in drift.read_prediction_log(log, window=2)] == [3, 4]
    assert drift.read_prediction_log(tmp_path / "absent.jsonl") == []


def test_run_check_writes_reports(tmp_path):
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps(make_reference()))
    log = tmp_path / "p.jsonl"
    log.write_text("\n".join(json.dumps(e) for e in make_entries(200, brightness=0.2)))
    params = {
        "monitoring": {
            **CFG,
            "log_path": str(log),
            "reference_path": str(ref_path),
            "report_dir": str(tmp_path / "rep"),
        }
    }
    report, paths = drift.run_check(params)
    assert report["status"] == "drift"
    assert json.loads(open(paths["json"]).read())["status"] == "drift"
    html = open(paths["html"], encoding="utf-8").read()
    assert "drift" in html and "<svg" in html


def test_html_escapes_content():
    page = drift.render_html({"checked_at": "<x>", "status": "ok", "alerts": ["<script>"], "features": {}}, None, [])
    assert "<script>" not in page


def test_exporter_sets_gauges():
    reg = CollectorRegistry()
    m = DriftMetrics(reg)
    report = drift.compute_drift(make_reference(), make_entries(brightness=0.2), CFG)
    m.update(report)
    assert reg.get_sample_value("asl_drift_detected") == 1.0
    assert reg.get_sample_value("asl_retrain_recommended") == 1.0
    assert reg.get_sample_value("asl_drift_data_ready") == 1.0
    assert reg.get_sample_value("asl_drift_psi", {"feature": "brightness"}) > 0.2


def test_exporter_not_ready_without_data():
    reg = CollectorRegistry()
    m = DriftMetrics(reg)
    m.update(drift.compute_drift(None, [], CFG))
    assert reg.get_sample_value("asl_drift_data_ready") == 0.0
    assert reg.get_sample_value("asl_drift_detected") == 0.0
