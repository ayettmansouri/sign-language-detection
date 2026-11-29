"""Fixtures partagees : les tests ne dependent PAS du fichier best.onnx
(il est versionne par DVC et absent en CI)."""

import os
import sys
from pathlib import Path

# Le journal de predictions par defaut est desactive pendant les tests
os.environ.setdefault("PREDICTION_LOG_ENABLED", "0")
# `src/` (racine du depot) est utilise pour generer un faux modele ONNX
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import app.main as main  # noqa: E402
from app import monitoring as mon  # noqa: E402


class FakeEngine:
    """Remplace YOLOInference : renvoie toujours une detection 'A'."""

    conf_threshold = 0.25
    iou_threshold = 0.45
    device = "CPU"

    def predict(self, image_bytes, conf=None, iou=None):
        detections = [
            {
                "label": "A",
                "confidence": 0.9,
                "bbox": {"x1": 10.0, "y1": 10.0, "x2": 100.0, "y2": 120.0},
            }
        ]
        return detections, 12.3, {"brightness": 0.5, "width": 64, "height": 64}


@pytest.fixture
def prediction_log(monkeypatch, tmp_path) -> Path:
    """Redirige le journal des predictions vers un fichier temporaire."""
    path = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(main, "prediction_logger", mon.PredictionLogger(str(path)))
    return path


@pytest.fixture
def client(monkeypatch, prediction_log):
    """Client avec un moteur factice charge (le lifespan n'est pas execute)."""
    monkeypatch.setattr(main, "engine", FakeEngine())
    return TestClient(main.app)


@pytest.fixture
def client_no_model(monkeypatch):
    """Client sans modele charge : l'API doit repondre 503."""
    monkeypatch.setattr(main, "engine", None)
    return TestClient(main.app)
