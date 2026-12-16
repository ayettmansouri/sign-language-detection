"""Pipeline reel prepare -> train -> export -> evaluate -> register sur un mini jeu de donnees synthetique.

Lent (~1 min, CPU) : active avec  RUN_PIPELINE_SMOKE=1  et  YOLO_WEIGHTS=<chemin vers yolov8n.pt>
(poids pre-entraines, pour rester hors-ligne). Ignore par defaut en CI.
"""

import json
import os
import shutil
from pathlib import Path

import pytest
import yaml

from src.utils.synthetic import make_yolo_dataset

WEIGHTS = os.getenv("YOLO_WEIGHTS", "")
pytestmark = pytest.mark.skipif(
    not (os.getenv("RUN_PIPELINE_SMOKE") and Path(WEIGHTS).is_file()),
    reason="RUN_PIPELINE_SMOKE=1 et YOLO_WEIGHTS requis",
)


def test_full_pipeline(tmp_path, monkeypatch):
    pytest.importorskip("ultralytics")
    root = Path(__file__).resolve().parents[2]
    shutil.copy(WEIGHTS, tmp_path / "yolov8n.pt")
    make_yolo_dataset(tmp_path / "data" / "raw", n_train=12, n_val=4, n_test=4, nc=3, size=128)
    params = yaml.safe_load((root / "params.yaml").read_text())
    params["train"].update(epochs=1, batch=4, imgsz=128, workers=0, device="cpu", model="yolov8n.pt")
    params["export"]["imgsz"] = 128
    params["evaluate"]["bench_runs"] = 5
    params["gate"].update(min_map50=0.0, min_map50_95=0.0)
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("YOLO_OFFLINE", "1")

    from prefect.testing.utilities import prefect_test_harness

    from src.orchestration.flows import training_pipeline

    with prefect_test_harness():
        out = training_pipeline("params.yaml")
    assert out["status"] == "promoted"
    assert (tmp_path / "models" / "best.onnx").is_file()
    assert json.loads((tmp_path / "reports" / "metrics.json").read_text())["gate"]["passed"]
