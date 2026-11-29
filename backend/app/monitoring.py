"""Observabilite de l'API : logs JSON structures, journal des predictions et
metriques Prometheus.

Principes :
  * aucune image n'est stockee ni journalisee (ENF-07) : on ne garde que des
    statistiques agregees (luminosite, taille, label, confiance...) ;
  * le journal des predictions (JSON Lines) alimente la detection de drift
    (src/monitoring/drift.py) ;
  * toute erreur d'ecriture du journal est silencieuse pour ne jamais faire
    echouer une requete de prediction.
"""

import json
import logging
import logging.handlers
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# ── Logs JSON (stdout) ───────────────────────────────────────────────────────


class JsonFormatter(logging.Formatter):
    """Formate chaque enregistrement de log en une ligne JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure le logger applicatif (idempotent)."""
    logger = logging.getLogger("asl")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(os.getenv("LOG_LEVEL", level).upper())
    return logger


def log_event(logger: logging.Logger, level: int, message: str, **fields) -> None:
    logger.log(level, message, extra={"extra_fields": fields})


# ── Journal des predictions (JSON Lines) ─────────────────────────────────────


class PredictionLogger:
    """Ecrit une ligne JSON par prediction dans un fichier tournant."""

    def __init__(self, path: Optional[str] = None, enabled: bool = True):
        self.path = Path(path or os.getenv("PREDICTION_LOG_PATH", "logs/predictions.jsonl"))
        # PREDICTION_LOG_ENABLED=0 desactive uniquement le journal par defaut (chemin non fourni)
        self.enabled = enabled and (path is not None or os.getenv("PREDICTION_LOG_ENABLED", "1") != "0")
        self._logger: Optional[logging.Logger] = None
        if self.enabled:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # delay=True : le fichier n'est cree qu'a la premiere prediction
                handler = logging.handlers.RotatingFileHandler(
                    self.path, maxBytes=5_000_000, backupCount=5, encoding="utf-8", delay=True
                )
                handler.setFormatter(logging.Formatter("%(message)s"))
                # un logger par fichier pour eviter de melanger plusieurs instances
                self._logger = logging.getLogger(f"asl.predictions.{self.path}")
                self._logger.handlers.clear()
                self._logger.addHandler(handler)
                self._logger.setLevel(logging.INFO)
                self._logger.propagate = False
            except OSError:
                # dossier non inscriptible : on continue sans journal
                self._logger = None
                self.enabled = False

    def record(
        self,
        *,
        request_id: str,
        endpoint: str,
        model_version: str,
        detections: list,
        inference_ms: float,
        stats: dict,
        conf_threshold: float,
    ) -> dict:
        top = max(detections, key=lambda d: d["confidence"], default=None)
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "endpoint": endpoint,
            "model_version": model_version,
            "n_detections": len(detections),
            "top_label": top["label"] if top else None,
            "top_confidence": top["confidence"] if top else None,
            "inference_ms": inference_ms,
            "brightness": stats.get("brightness"),
            "width": stats.get("width"),
            "height": stats.get("height"),
            "conf_threshold": conf_threshold,
        }
        if self._logger is not None:
            try:
                self._logger.info(json.dumps(entry))
            except Exception:  # noqa: BLE001 - ne jamais casser une requete
                pass
        return entry


# ── Metriques Prometheus ─────────────────────────────────────────────────────

REQUESTS = Counter("asl_requests_total", "Nombre de requetes HTTP", ["method", "endpoint", "status"])
REQUEST_SECONDS = Histogram(
    "asl_request_seconds",
    "Duree totale d'une requete HTTP (s)",
    ["endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
INFERENCE_SECONDS = Histogram(
    "asl_inference_seconds",
    "Duree de l'inference ONNX seule (s)",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1),
)
DETECTIONS_PER_IMAGE = Histogram(
    "asl_detections_per_image",
    "Nombre de detections par image",
    buckets=(0, 1, 2, 3, 5, 10),
)
TOP_CONFIDENCE = Histogram(
    "asl_top_confidence",
    "Confiance de la meilleure detection",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
BRIGHTNESS = Histogram(
    "asl_image_brightness",
    "Luminosite moyenne des images recues (0-1)",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
PREDICTIONS_BY_LABEL = Counter("asl_predictions_total", "Predictions par lettre (meilleure detection)", ["label"])
NO_DETECTION = Counter("asl_no_detection_total", "Images sans aucune detection")
MODEL_LOADED = Gauge("asl_model_loaded", "1 si le modele ONNX est charge")
MODEL_INFO = Gauge("asl_model_info", "Version du modele servi", ["version"])


def observe_prediction(detections: list, inference_ms: float, stats: dict) -> None:
    INFERENCE_SECONDS.observe(inference_ms / 1000.0)
    DETECTIONS_PER_IMAGE.observe(len(detections))
    if stats.get("brightness") is not None:
        BRIGHTNESS.observe(stats["brightness"])
    if detections:
        top = max(detections, key=lambda d: d["confidence"])
        TOP_CONFIDENCE.observe(top["confidence"])
        PREDICTIONS_BY_LABEL.labels(label=top["label"]).inc()
    else:
        NO_DETECTION.inc()


def render_metrics() -> tuple:
    return generate_latest(), CONTENT_TYPE_LATEST


def now() -> float:
    return time.perf_counter()
