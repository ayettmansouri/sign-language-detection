"""Etape DVC `export` : conversion des poids PyTorch en ONNX + verification.

Usage :  python -m src.models.export --config params.yaml
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from src.utils.config import get, load_params


def verify_onnx(path, nc: int, imgsz: int) -> dict:
    """Charge le modele avec ONNX Runtime et controle la forme de sortie (1, 4+nc, N)."""
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.run(None, {inp.name: np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)})[0]
    if out.ndim != 3 or out.shape[1] != 4 + nc:
        raise ValueError(f"sortie ONNX inattendue {out.shape}, attendu (1, {4 + nc}, N)")
    return {
        "input_shape": list(inp.shape),
        "output_shape": list(out.shape),
        "size_mb": round(Path(path).stat().st_size / 1e6, 3),
    }


def export_onnx(params: dict, yolo_cls=None, nc: int = None) -> dict:
    train, exp = params["train"], params["export"]
    weights = train.get("output_model", "models/best.pt")
    if yolo_cls is None:
        from ultralytics import YOLO as yolo_cls  # noqa: N811

    model = yolo_cls(weights)
    produced = Path(str(model.export(format="onnx", imgsz=exp["imgsz"], dynamic=False)))
    target = Path(exp.get("output_onnx", "models/best.onnx"))
    target.parent.mkdir(parents=True, exist_ok=True)
    if produced.resolve() != target.resolve():
        shutil.move(str(produced), str(target))

    if nc is None:
        from src.data.dataset import class_names, read_data_yaml

        cfg = read_data_yaml(get(params, "data.yaml_path", "data/raw/data.yaml"))
        nc = int(cfg.get("nc", len(class_names(cfg))))
    info = verify_onnx(target, nc, exp["imgsz"])
    out = Path("reports/export/onnx_info.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="params.yaml")
    args = ap.parse_args(argv)
    print(export_onnx(load_params(args.config)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
