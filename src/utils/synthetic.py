"""Donnees synthetiques pour les tests, la CI et les demonstrations hors-ligne.

* make_fake_onnx : petit modele ONNX qui renvoie toujours les memes detections
  (meme format de sortie que YOLOv8 : (1, 4 + nc, N)) ;
* make_yolo_dataset : mini jeu de donnees au format YOLO (images + labels +
  data.yaml) pour tester le pipeline sans telecharger le vrai jeu de donnees.
"""

import shutil
from pathlib import Path
from typing import Optional

import numpy as np

LETTERS = [chr(ord("A") + i) for i in range(26)]


def make_fake_onnx(
    path, nc: int = 26, input_size: int = 416, anchors: int = 3549, detections: Optional[list] = None
) -> Path:
    """Ecrit un modele ONNX factice.

    detections : liste de dicts {"anchor": int, "box": (cx, cy, w, h), "cls": int,
    "score": float} (coordonnees en pixels de l'image d'entree).
    Par defaut : une detection de la classe 0 (A) avec une confiance de 0,93.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    if detections is None:
        c = input_size / 2
        detections = [{"anchor": 0, "box": (c, c, input_size * 0.3, input_size * 0.4), "cls": 0, "score": 0.93}]
    const = np.zeros((1, 4 + nc, anchors), dtype=np.float32)
    for d in detections:
        const[0, 0:4, d["anchor"]] = d["box"]
        const[0, 4 + d["cls"], d["anchor"]] = d["score"]

    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, input_size, input_size])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + nc, anchors])
    nodes = [
        helper.make_node("ReduceSum", ["images"], ["s"], keepdims=0),
        helper.make_node("Mul", ["s", "zero"], ["z"]),
        helper.make_node("Add", ["c", "z"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes,
        "fake_yolo",
        [x],
        [y],
        [numpy_helper.from_array(const, "c"), numpy_helper.from_array(np.array(0, dtype=np.float32), "zero")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _write_image(path: Path, seed: int, size: int, cls: int) -> None:
    from PIL import Image

    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    img = Image.fromarray(base)
    img.save(path, format="JPEG", quality=90)


def make_yolo_dataset(
    root,
    n_train: int = 8,
    n_val: int = 3,
    n_test: int = 3,
    nc: int = 3,
    size: int = 64,
    leak: bool = False,
    absolute_paths: bool = False,
) -> Path:
    """Cree un mini jeu de donnees YOLO et renvoie le chemin de data.yaml.

    leak=True copie une image d'entrainement dans le jeu de test (fuite).
    """
    import yaml

    root = Path(root)
    counts = {"train": n_train, "valid": n_val, "test": n_test}
    seed = 0
    for split, n in counts.items():
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        for i in range(n):
            seed += 1
            cls = i % nc
            stem = f"{split}_{i:03d}"
            _write_image(root / split / "images" / f"{stem}.jpg", seed, size, cls)
            cx, cy, w, h = 0.5, 0.5, 0.4 + 0.02 * (i % 5), 0.5
            (root / split / "labels" / f"{stem}.txt").write_text(f"{cls} {cx} {cy} {w} {h}\n", encoding="utf-8")
    if leak and n_train and n_test:
        src = root / "train" / "images" / "train_000.jpg"
        shutil.copy(src, root / "test" / "images" / "test_leak.jpg")
        shutil.copy(root / "train" / "labels" / "train_000.txt", root / "test" / "labels" / "test_leak.txt")

    def p(split):
        rel = f"{split}/images"
        return str((root / rel).resolve()) if absolute_paths else f"../{rel}"

    cfg = {"train": p("train"), "val": p("valid"), "test": p("test"), "nc": nc, "names": LETTERS[:nc]}
    yaml_path = root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return yaml_path
