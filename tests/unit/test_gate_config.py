import pytest

from src.models.gate import check_gate
from src.utils.config import get, load_params, tracking_uri

GATE = {"min_map50": 0.9, "min_map50_95": 0.65, "max_latency_ms_p95": 100}


def test_gate_passes():
    r = check_gate({"map50": 0.95, "map50_95": 0.7, "latency_ms_p95": 20}, GATE)
    assert r["passed"] and not r["failures"]


@pytest.mark.parametrize(
    "metrics",
    [
        {"map50": 0.5, "map50_95": 0.7, "latency_ms_p95": 20},
        {"map50": 0.95, "map50_95": 0.3, "latency_ms_p95": 20},
        {"map50": 0.95, "map50_95": 0.7, "latency_ms_p95": 500},
        {"map50": 0.95, "map50_95": 0.7},  # metrique manquante
    ],
)
def test_gate_fails(metrics):
    r = check_gate(metrics, GATE)
    assert not r["passed"] and r["failures"]


def test_params_file_is_consistent():
    params = load_params("params.yaml")
    assert get(params, "train.imgsz") == get(params, "export.imgsz")
    assert get(params, "gate.min_map50") > 0
    assert get(params, "missing.key", "d") == "d"


def test_tracking_uri_env_override(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    assert tracking_uri({}) == "http://mlflow:5000"
