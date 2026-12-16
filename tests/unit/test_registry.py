"""Model Registry MLflow : staging, promotion conditionnelle, rollback (store SQLite temporaire)."""

import mlflow
import pytest
from mlflow import MlflowClient

from src.models import register as reg

PARAMS = {
    "registry": {"model_name": "m", "staging_alias": "staging", "production_alias": "production"},
    "gate": {"min_improvement": 0.0},
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def new_run(client, tmp_path):
    exp = client.create_experiment(
        f"e{len(list(tmp_path.iterdir()))}-{id(tmp_path)}-{client.search_experiments().__len__()}"
    )
    run = client.create_run(exp)
    f = tmp_path / "best.pt"
    f.write_bytes(b"x")
    client.log_artifact(run.info.run_id, str(f), "weights")
    return run.info.run_id


def do_register(client, tmp_path, map50, passed=True):
    metrics = {
        "map50": map50,
        "map50_95": 0.7,
        "latency_ms_p95": 20,
        "gate": {"passed": passed, "failures": [] if passed else ["x"]},
    }
    return reg.register(
        PARAMS,
        client=client,
        run_info={"run_id": new_run(client, tmp_path), "git_sha": "abc", "data_md5": "d"},
        metrics=metrics,
    )


def test_register_passing_goes_to_staging(client, tmp_path):
    r = do_register(client, tmp_path, 0.95)
    assert r["version"] == 1 and r["alias"] == "staging"
    assert reg.status(PARAMS, client)["aliases"]["staging"] == 1


def test_register_failing_gate_never_staged(client, tmp_path):
    r = do_register(client, tmp_path, 0.5, passed=False)
    assert r["alias"] is None and r["gate_failures"]
    assert reg.promote(PARAMS, client)["promoted"] is False


def test_promote_first_then_only_if_better(client, tmp_path):
    do_register(client, tmp_path, 0.93)
    assert reg.promote(PARAMS, client)["promoted"] is True
    assert reg.promote(PARAMS, client)["reason"] == "cette version est deja en production"

    do_register(client, tmp_path, 0.91)  # moins bon -> refuse
    refused = reg.promote(PARAMS, client)
    assert refused["promoted"] is False and refused["production_version"] == 1

    do_register(client, tmp_path, 0.97)  # meilleur -> accepte
    ok = reg.promote(PARAMS, client)
    assert ok["promoted"] and ok["version"] == 3 and ok["previous_production"] == 1


def test_rollback_to_previous_valid_version(client, tmp_path):
    do_register(client, tmp_path, 0.93)
    reg.promote(PARAMS, client)
    do_register(client, tmp_path, 0.96)
    reg.promote(PARAMS, client)
    r = reg.rollback(PARAMS, client)
    assert r == {"rolled_back": True, "from_version": 2, "to_version": 1}
    assert reg.status(PARAMS, client)["aliases"]["production"] == 1
    assert reg.rollback(PARAMS, client)["rolled_back"] is False  # plus d'anterieure
    assert reg.rollback(PARAMS, client, to_version=99)["rolled_back"] is False
