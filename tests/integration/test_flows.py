"""Flows Prefect avec etapes simulees (aucun entrainement reel) : logique de decision uniquement."""

import pytest
from prefect.testing.utilities import prefect_test_harness

from src.orchestration import flows


@pytest.fixture(scope="module", autouse=True)
def harness():
    with prefect_test_harness():
        yield


def patch_steps(monkeypatch, gate_passed=True, promoted=True, retrain=False, calls=None):
    calls = calls if calls is not None else []

    def rec(name, value):
        def fn(*a, **k):
            calls.append(name)
            return value

        return fn

    monkeypatch.setattr(flows.dataset_stage, "main", lambda argv: calls.append("validate") or 0)
    monkeypatch.setattr(flows.train_stage, "run_training", rec("train", {"run_id": "r"}))
    monkeypatch.setattr(flows.export_stage, "export_onnx", rec("export", {}))
    metrics = {
        "map50": 0.95,
        "map50_95": 0.7,
        "latency_ms_p95": 10,
        "gate": {"passed": gate_passed, "failures": [] if gate_passed else ["map50 trop bas"]},
    }
    monkeypatch.setattr(flows.evaluate_stage, "evaluate", rec("evaluate", metrics))
    monkeypatch.setattr(flows.register_stage, "register", rec("register", {"version": 2}))
    monkeypatch.setattr(flows.register_stage, "promote", rec("promote", {"promoted": promoted}))
    monkeypatch.setattr(
        flows,
        "run_check",
        lambda p: (
            {"status": "drift" if retrain else "ok", "n_samples": 500, "alerts": [], "retrain_recommended": retrain},
            {"html": "x.html"},
        ),
    )
    return calls


def test_full_pipeline_promotes(monkeypatch):
    calls = patch_steps(monkeypatch)
    out = flows.training_pipeline("params.yaml")
    assert out["status"] == "promoted"
    assert calls == ["validate", "train", "export", "evaluate", "register", "promote"]


def test_gate_failure_is_rejected_and_never_promoted(monkeypatch):
    calls = patch_steps(monkeypatch, gate_passed=False)
    out = flows.training_pipeline("params.yaml")
    assert out["status"] == "rejected" and out["failures"]
    assert "promote" not in calls


def test_staged_when_promotion_refused(monkeypatch):
    patch_steps(monkeypatch, promoted=False)
    assert flows.training_pipeline("params.yaml")["status"] == "staged"


def test_validation_failure_stops_pipeline(monkeypatch):
    calls = patch_steps(monkeypatch)
    monkeypatch.setattr(flows.dataset_stage, "main", lambda argv: 1)
    with pytest.raises(Exception):
        flows.training_pipeline("params.yaml")
    assert "train" not in calls


def test_continuous_training_skips_without_drift(monkeypatch):
    calls = patch_steps(monkeypatch, retrain=False)
    assert flows.continuous_training("params.yaml")["action"] == "none"
    assert "train" not in calls


def test_continuous_training_retrains_on_drift(monkeypatch):
    calls = patch_steps(monkeypatch, retrain=True)
    out = flows.continuous_training("params.yaml")
    assert out["action"] == "retrained" and "train" in calls


def test_force_retrains(monkeypatch):
    patch_steps(monkeypatch, retrain=False)
    assert flows.continuous_training("params.yaml", force=True)["action"] == "retrained"


def test_ingestion_flow_validates_after_download(monkeypatch):
    calls = patch_steps(monkeypatch)
    monkeypatch.setattr(
        flows.ingest_stage, "ingest", lambda params, add_to_dvc=True: calls.append("ingest") or {"dest": "d"}
    )
    assert flows.ingestion_flow("params.yaml", add_to_dvc=False) == {"dest": "d"}
    assert calls == ["ingest", "validate"]
