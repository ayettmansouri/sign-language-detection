"""Chargement de params.yaml (source unique des hyperparametres et seuils)."""

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PARAMS = "params.yaml"


def load_params(path: str = DEFAULT_PARAMS) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get(params: dict, dotted: str, default: Any = None) -> Any:
    """get(params, "train.epochs") -> params["train"]["epochs"] (ou default)."""
    node: Any = params
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def tracking_uri(params: dict) -> str:
    """URI MLflow : la variable d'environnement MLFLOW_TRACKING_URI l'emporte."""
    return os.getenv("MLFLOW_TRACKING_URI") or get(params, "mlflow.tracking_uri", "sqlite:///mlruns/mlflow.db")


def ensure_parent(path: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
