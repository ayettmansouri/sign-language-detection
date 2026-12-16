"""Etape DVC `evaluate` : metriques de test, latence ONNX, reference de drift, quality gate.

Produit :
  reports/metrics.json              metriques suivies par DVC (dvc metrics show / diff)
  reports/monitoring/reference.json distribution de reference pour la detection de drift
  models/model_info.json            metadonnees lues par l'API (/model/metadata)
et journalise les resultats dans le run MLflow d'entrainement (prefixe `test_`).

Usage :  python -m src.models.evaluate --config params.yaml [--fail-on-gate]
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from src.data.dataset import list_images, read_data_yaml, resolve_split_dir, resolved_data_yaml
from src.models.gate import check_gate
from src.utils.config import get, load_params, tracking_uri
from src.utils.provenance import dvc_md5, git_sha

METRICS_PATH = "reports/metrics.json"


def _percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def extract_detection_metrics(res) -> dict:
    """Extrait les metriques d'un objet `DetMetrics` Ultralytics."""
    rd = dict(getattr(res, "results_dict", {}) or {})
    box = res.box
    p = float(rd.get("metrics/precision(B)", getattr(box, "mp", 0.0)))
    r = float(rd.get("metrics/recall(B)", getattr(box, "mr", 0.0)))
    names = getattr(res, "names", {}) or {}
    per_class = {}
    for cid, ap in zip(getattr(box, "ap_class_index", []), getattr(box, "ap50", [])):
        per_class[str(names.get(int(cid), cid))] = round(float(ap), 4)
    return {
        "map50": round(float(rd.get("metrics/mAP50(B)", getattr(box, "map50", 0.0))), 4),
        "map50_95": round(float(rd.get("metrics/mAP50-95(B)", getattr(box, "map", 0.0))), 4),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if (p + r) else 0.0,
        "per_class_map50": dict(sorted(per_class.items())),
    }


def benchmark_onnx(onnx_path, images: list, imgsz: int, conf: float, iou: float, bench_runs: int, ref_max: int):
    """Mesure la latence et construit la distribution de reference (drift)."""
    from backend.app.inference import YOLOInference

    engine = YOLOInference(str(onnx_path), input_size=imgsz, conf_threshold=conf, iou_threshold=iou)
    payloads = [p.read_bytes() for p in images[:ref_max]]
    synthetic = not payloads
    if synthetic:  # pas d'images de test : bruit aleatoire (latence uniquement)
        from PIL import Image
        import io

        rng = np.random.default_rng(0)
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 256, (imgsz, imgsz, 3), dtype=np.uint8)).save(buf, format="JPEG")
        payloads = [buf.getvalue()]

    for _ in range(3):  # chauffe
        engine.predict(payloads[0])

    model_ms, total_ms = [], []
    for i in range(bench_runs):
        t0 = time.perf_counter()
        _, ms, _ = engine.predict(payloads[i % len(payloads)])
        total_ms.append((time.perf_counter() - t0) * 1000)
        model_ms.append(ms)

    brightness, confidences, labels = [], [], []
    no_det = 0
    if not synthetic:
        for data in payloads:
            dets, _, stats = engine.predict(data)
            brightness.append(stats["brightness"])
            if dets:
                top = max(dets, key=lambda d: d["confidence"])
                confidences.append(top["confidence"])
                labels.append(top["label"])
            else:
                no_det += 1

    latency = {
        "latency_ms_p50": round(statistics.median(model_ms), 3),
        "latency_ms_p95": round(_percentile(model_ms, 95), 3),
        "latency_total_ms_p50": round(statistics.median(total_ms), 3),
        "latency_total_ms_p95": round(_percentile(total_ms, 95), 3),
        "latency_source": "synthetic" if synthetic else "test_images",
    }
    reference = {
        "n_images": len(brightness),
        "brightness": brightness,
        "top_confidence": confidences,
        "label_counts": {k: labels.count(k) for k in sorted(set(labels))},
        "no_detection_rate": round(no_det / len(brightness), 4) if brightness else None,
    }
    return latency, reference


def evaluate(params: dict, yolo_cls=None) -> dict:
    ev, gate = params["evaluate"], params.get("gate", {})
    imgsz = params["export"]["imgsz"]
    yaml_path = get(params, "data.yaml_path", "data/raw/data.yaml")
    cfg = read_data_yaml(yaml_path)
    split = ev.get("split", "test")
    if resolve_split_dir(yaml_path, cfg, split) is None:  # pas de jeu de test -> validation
        split = "val"
    data_yaml = resolved_data_yaml(yaml_path, "runs/_resolved")

    if yolo_cls is None:
        from ultralytics import YOLO as yolo_cls  # noqa: N811

    weights = params["train"].get("output_model", "models/best.pt")
    kwargs = dict(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        project=str(Path("reports/evaluate").resolve()),
        name="val",
        exist_ok=True,
        plots=True,
    )
    if get(params, "train.device"):
        kwargs["device"] = params["train"]["device"]
    res = yolo_cls(weights).val(**kwargs)
    metrics = extract_detection_metrics(res)

    onnx_path = Path(params["export"].get("output_onnx", "models/best.onnx"))
    images = list_images(resolve_split_dir(yaml_path, cfg, split) or Path("."))
    latency, reference = benchmark_onnx(
        onnx_path,
        images,
        imgsz,
        ev.get("conf", 0.25),
        ev.get("iou", 0.45),
        ev.get("bench_runs", 50),
        ev.get("reference_max_images", 500),
    )
    metrics.update(latency)
    metrics["split"] = split
    metrics["n_eval_images"] = len(images)
    metrics["onnx_size_mb"] = round(onnx_path.stat().st_size / 1e6, 3)
    weakest = sorted(metrics["per_class_map50"].items(), key=lambda kv: kv[1])[:3]
    metrics["weakest_classes"] = {k: v for k, v in weakest}
    metrics["gate"] = check_gate(metrics, gate)

    sha = git_sha()
    reference.update({"split": split, "imgsz": imgsz, "git_sha": sha})
    run_name = params["train"]["run_name"]
    info = {
        "model_version": f"yolov8n-asl-{run_name}-{sha[:7]}",
        "architecture": Path(params["train"]["model"]).stem.upper().replace("YOLOV", "YOLOv"),
        "map50": metrics["map50"],
        "map50_95": metrics["map50_95"],
        "classes": len(metrics["per_class_map50"]),
        "git_sha": sha,
        "data_md5": dvc_md5(),
    }

    Path(METRICS_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(METRICS_PATH).write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    ref_path = Path(get(params, "monitoring.reference_path", "reports/monitoring/reference.json"))
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path.write_text(json.dumps(reference, indent=2), encoding="utf-8")
    Path("models/model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    _log_to_mlflow(params, metrics)
    return metrics


def _log_to_mlflow(params: dict, metrics: dict) -> None:
    """Ajoute les metriques de test au run d'entrainement (sans jamais bloquer le pipeline)."""
    run_info = Path("reports/train/run_info.json")
    if not run_info.is_file():
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri(params))
        with mlflow.start_run(run_id=json.loads(run_info.read_text())["run_id"]):
            flat = {f"test_{k}": float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
            mlflow.log_metrics(flat)
            mlflow.log_metric("test_gate_passed", 1.0 if metrics["gate"]["passed"] else 0.0)
            mlflow.log_artifact(METRICS_PATH, "evaluation")
            ref = get(params, "monitoring.reference_path", "reports/monitoring/reference.json")
            if Path(ref).is_file():
                mlflow.log_artifact(ref, "evaluation")
            if Path("reports/evaluate/val").is_dir():
                mlflow.log_artifacts("reports/evaluate/val", "evaluation/plots")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] journalisation MLflow impossible : {exc}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="params.yaml")
    ap.add_argument("--fail-on-gate", action="store_true", help="code de sortie 1 si le quality gate echoue")
    args = ap.parse_args(argv)
    metrics = evaluate(load_params(args.config))
    g = metrics["gate"]
    print(f"mAP@0.5={metrics['map50']}  mAP@[.5:.95]={metrics['map50_95']}  p95={metrics['latency_ms_p95']} ms")
    print("Quality gate :", "OK" if g["passed"] else "ECHEC -> " + "; ".join(g["failures"]))
    return 1 if (args.fail_on_gate and not g["passed"]) else 0


if __name__ == "__main__":
    sys.exit(main())
