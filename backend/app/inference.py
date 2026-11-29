"""Moteur d'inference ONNX Runtime pour YOLOv8 (detection des lettres A-Z).

Differences avec la premiere version :
  * post-traitement vectorise NumPy (la boucle Python sur les ~3500-8400 ancres
    coutait plusieurs dizaines de ms par image) ; le resultat est identique, ce
    que verifie tests/test_inference.py contre l'implementation d'origine ;
  * seuils `conf` / `iou` passes a chaque appel : plus d'etat partage modifie
    par les requetes concurrentes ;
  * statistiques d'image (luminosite, taille) renvoyees pour le monitoring ;
  * image illisible -> InvalidImageError (l'API repond 400, pas 500).
"""

import io
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from PIL import Image

# ASL classes A-Z
CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
]  # fmt: skip

MODEL_VERSION = "yolov8n-asl-e1"

# Valeurs par defaut (resultats de l'experience E1) si models/model_info.json est absent.
DEFAULT_MODEL_INFO = {
    "model_version": MODEL_VERSION,
    "architecture": "YOLOv8n",
    "map50": 0.945,
    "map50_95": 0.790,
}


class InvalidImageError(ValueError):
    """Le fichier recu n'est pas une image exploitable."""


def load_model_info(path: Optional[str]) -> dict:
    """Lit les metadonnees ecrites par `src.models.evaluate` (ou renvoie les valeurs par defaut)."""
    info = dict(DEFAULT_MODEL_INFO)
    if not path:
        return info
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return info
    if isinstance(data, dict):
        for key in DEFAULT_MODEL_INFO:
            if key in data:
                info[key] = data[key]
    return info


def _iou_one_vs_many(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """IoU entre une boite (x1, y1, x2, y2) et un tableau de boites (n, 4)."""
    ix1 = np.maximum(box[0], others[:, 0])
    iy1 = np.maximum(box[1], others[:, 1])
    ix2 = np.minimum(box[2], others[:, 2])
    iy2 = np.minimum(box[3], others[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area1 = (box[2] - box[0]) * (box[3] - box[1])
    area2 = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    union = area1 + area2 - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


class YOLOInference:
    def __init__(
        self,
        model_path: str,
        input_size: int = 416,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ):
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model_version = MODEL_VERSION

        # GPU si disponible, sinon CPU (evite l'avertissement ONNX Runtime sur CUDA absent)
        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self.session = ort.InferenceSession(model_path, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.device = "GPU" if self.session.get_providers()[0] == "CUDAExecutionProvider" else "CPU"

    # ── Pre-traitement ────────────────────────────────────────────────────────
    def preprocess(self, image_bytes: bytes) -> tuple:
        """Decode, redimensionne (etirement, comme l'export Roboflow) et normalise dans [0, 1].

        Retourne (tenseur NCHW, largeur d'origine, hauteur d'origine, luminosite moyenne 0-1).
        """
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as exc:  # noqa: BLE001 - PIL leve des types varies (OSError, SyntaxError...)
            raise InvalidImageError("image illisible ou corrompue") from exc
        orig_w, orig_h = image.size

        resized = image.resize((self.input_size, self.input_size))
        img_array = np.asarray(resized, dtype=np.float32) / 255.0
        brightness = float(img_array.mean())
        # HWC -> CHW -> NCHW
        tensor = np.ascontiguousarray(img_array.transpose(2, 0, 1)[np.newaxis, :])
        return tensor, orig_w, orig_h, brightness

    # ── Post-traitement vectorise ─────────────────────────────────────────────
    def postprocess(
        self,
        output,
        orig_w: int,
        orig_h: int,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
    ) -> list:
        """Filtre par confiance, convertit les boites vers l'image d'origine, applique la NMS."""
        conf = self.conf_threshold if conf is None else conf
        iou = self.iou_threshold if iou is None else iou

        preds = np.asarray(output[0])
        if preds.ndim == 3:  # (1, 4 + nc, N) -> (4 + nc, N)
            preds = preds[0]
        preds = preds.T  # (N, 4 + nc)

        scores_all = preds[:, 4:]
        class_ids = scores_all.argmax(axis=1)
        confidences = scores_all[np.arange(len(scores_all)), class_ids]
        keep = confidences >= conf
        if not keep.any():
            return []

        preds, class_ids, confidences = preds[keep], class_ids[keep], confidences[keep]
        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]

        # Coordonnees dans l'image d'origine (meme ordre d'operations que la version d'origine)
        x1 = (cx - w / 2) / self.input_size * orig_w
        y1 = (cy - h / 2) / self.input_size * orig_h
        x2 = (cx + w / 2) / self.input_size * orig_w
        y2 = (cy + h / 2) / self.input_size * orig_h

        boxes = np.round(np.stack([x1, y1, x2, y2], axis=1).astype(np.float64), 2)
        confs = np.round(confidences.astype(np.float64), 4)

        order = np.argsort(-confs, kind="stable")
        boxes, confs, class_ids = boxes[order], confs[order], class_ids[order]

        # NMS gloutonne (independante de la classe, comme la version d'origine)
        kept = []
        remaining = np.arange(len(boxes))
        while remaining.size:
            best = remaining[0]
            kept.append(best)
            if remaining.size == 1:
                break
            rest = remaining[1:]
            remaining = rest[_iou_one_vs_many(boxes[best], boxes[rest]) < iou]

        return [
            {
                "label": CLASSES[int(class_ids[i])],
                "confidence": float(confs[i]),
                "bbox": {
                    "x1": float(boxes[i, 0]),
                    "y1": float(boxes[i, 1]),
                    "x2": float(boxes[i, 2]),
                    "y2": float(boxes[i, 3]),
                },
            }
            for i in kept
        ]

    # ── Pipeline complet ──────────────────────────────────────────────────────
    def predict(self, image_bytes: bytes, conf: Optional[float] = None, iou: Optional[float] = None) -> tuple:
        """Retourne (detections, temps d'inference ONNX en ms, statistiques d'image)."""
        tensor, orig_w, orig_h, brightness = self.preprocess(image_bytes)

        start = time.perf_counter()
        output = self.session.run(None, {self.input_name: tensor})
        elapsed_ms = (time.perf_counter() - start) * 1000

        detections = self.postprocess(output, orig_w, orig_h, conf=conf, iou=iou)
        stats = {"brightness": brightness, "width": orig_w, "height": orig_h}
        return detections, round(elapsed_ms, 2), stats
