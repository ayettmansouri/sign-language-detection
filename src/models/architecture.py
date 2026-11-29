"""Definition de l'architecture : choix du modele YOLOv8 et description (parametres, GFLOPs).

Le modele est un YOLOv8 pre-entraine sur COCO dont la tete est reconstruite pour les
26 lettres (transfert d'apprentissage par fine-tuning). Les variantes comparees :
  E1 yolov8n (3,2 M param., baseline retenue pour la latence CPU)  -  E2 yolov8s (11,2 M param.).

Usage :  python -m src.models.architecture --model yolov8n.pt
"""

import argparse
import json
import sys

VARIANTS = {
    "yolov8n": {"params_m": 3.2, "role": "baseline : faible latence CPU (ENF-01)"},
    "yolov8s": {"params_m": 11.2, "role": "experience E2 : meilleure precision, latence plus elevee"},
}


def build_model(weights: str = "yolov8n.pt", yolo_cls=None):
    """Instancie le modele a partir de poids pre-entraines ; la tete est adaptee a `nc` lors de train()."""
    if yolo_cls is None:
        from ultralytics import YOLO as yolo_cls  # noqa: N811 - import tardif (torch est lourd)
    return yolo_cls(weights)


def describe(weights: str = "yolov8n.pt") -> dict:
    model = build_model(weights)
    n_params = sum(p.numel() for p in model.model.parameters())
    stem = weights.rsplit(".", 1)[0]
    return {"weights": weights, "parameters": int(n_params), **VARIANTS.get(stem, {})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="yolov8n.pt")
    print(json.dumps(describe(ap.parse_args(argv).model), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
