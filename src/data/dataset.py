"""Validation et statistiques du jeu de donnees YOLO (etape DVC `prepare`).

Controles :
  * data.yaml lisible, noms de classes coherents avec `nc` ;
  * dossiers train / val (et test) retrouves, meme si data.yaml contient des
    chemins Roboflow ("../train/images") ou des chemins Colab absolus ;
  * un fichier label par image, lignes de label valides (classe, coordonnees) ;
  * FUITE DE DONNEES : meme image (hash MD5) presente dans plusieurs decoupages ;
  * desequilibre de classes.

Usage :  python -m src.data.dataset --config params.yaml
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import yaml

from src.utils.config import get, load_params

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = {"train": ("train",), "val": ("valid", "val"), "test": ("test",)}


def read_data_yaml(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def class_names(cfg: dict) -> list:
    names = cfg.get("names", [])
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=int)]
    return list(names)


def resolve_split_dir(yaml_path, cfg: dict, split: str) -> Optional[Path]:
    """Retrouve le dossier d'images d'un decoupage, de facon robuste."""
    base = Path(yaml_path).resolve().parent
    candidates = []
    value = cfg.get(split)
    if value:
        v = Path(str(value))
        if v.is_absolute():
            candidates.append(v)
        else:
            candidates.append(base / v)
            stripped = str(value)
            while stripped.startswith("../") or stripped.startswith("./"):
                stripped = stripped.split("/", 1)[1]
            candidates.append(base / stripped)
    for folder in SPLITS[split]:
        candidates.append(base / folder / "images")
    for c in candidates:
        if c.is_dir():
            return c.resolve()
    return None


def list_images(folder: Path) -> list:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)


def label_path(image_path: Path) -> Path:
    return image_path.parent.parent / "labels" / (image_path.stem + ".txt")


def parse_label_file(path: Path, nc: int):
    """Retourne (boites, erreurs). boites = [(cls, cx, cy, w, h)]."""
    boxes, errors = [], []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            errors.append(f"{path.name}:{n} format non 'detection' ({len(parts)} valeurs)")
            continue
        try:
            cls = int(parts[0])
            cx, cy, w, h = (float(x) for x in parts[1:])
        except ValueError:
            errors.append(f"{path.name}:{n} valeurs non numeriques")
            continue
        if not 0 <= cls < nc:
            errors.append(f"{path.name}:{n} classe {cls} hors de [0, {nc - 1}]")
        elif not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)) or w <= 0 or h <= 0:
            errors.append(f"{path.name}:{n} coordonnees hors de [0, 1]")
        else:
            boxes.append((cls, cx, cy, w, h))
    return boxes, errors


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dataset(yaml_path, max_label_errors: int = 20) -> dict:
    cfg = read_data_yaml(yaml_path)
    names = class_names(cfg)
    nc = int(cfg.get("nc", len(names)))
    errors, warnings = [], []
    if nc != len(names):
        errors.append(f"nc={nc} mais {len(names)} noms de classes dans data.yaml")

    report = {"nc": nc, "names": names, "splits": {}, "errors": errors, "warnings": warnings}
    hashes = defaultdict(list)
    train_counts = Counter()

    for split in ("train", "val", "test"):
        folder = resolve_split_dir(yaml_path, cfg, split)
        if folder is None:
            (errors if split != "test" else warnings).append(f"dossier d'images introuvable pour '{split}'")
            continue
        images = list_images(folder)
        stats = {"images": len(images), "missing_labels": 0, "empty_labels": 0, "boxes": 0}
        counts, widths, heights, label_errors = Counter(), [], [], []
        for img in images:
            hashes[file_md5(img)].append((split, img.name))
            lp = label_path(img)
            if not lp.is_file():
                stats["missing_labels"] += 1
                continue
            boxes, errs = parse_label_file(lp, nc)
            label_errors.extend(errs)
            if not boxes:
                stats["empty_labels"] += 1
            for cls, _, _, w, h in boxes:
                counts[names[cls] if cls < len(names) else str(cls)] += 1
                widths.append(w)
                heights.append(h)
        stats["boxes"] = sum(counts.values())
        stats["class_counts"] = dict(sorted(counts.items()))
        if widths:
            stats["box_width_mean"] = round(sum(widths) / len(widths), 4)
            stats["box_height_mean"] = round(sum(heights) / len(heights), 4)
        if label_errors:
            stats["label_errors"] = len(label_errors)
            errors.extend(label_errors[:max_label_errors])
        if stats["missing_labels"]:
            warnings.append(f"{split}: {stats['missing_labels']} image(s) sans fichier label")
        if not images:
            errors.append(f"{split}: aucun image trouvee dans {folder}")
        report["splits"][split] = stats
        if split == "train":
            train_counts = counts

    # fuite de donnees : meme contenu dans plusieurs decoupages
    leaks = [v for v in hashes.values() if len({s for s, _ in v}) > 1]
    within = sum(len(v) - 1 for v in hashes.values() if len({s for s, _ in v}) == 1 and len(v) > 1)
    report["leakage"] = {
        "duplicates_across_splits": len(leaks),
        "duplicates_within_split": within,
        "examples": [[f"{s}/{n}" for s, n in v] for v in leaks[:5]],
    }
    if leaks:
        warnings.append(f"FUITE possible : {len(leaks)} image(s) identiques dans plusieurs decoupages")

    # desequilibre de classes (apprentissage)
    if train_counts and names:
        missing = [n for n in names if train_counts.get(n, 0) == 0]
        if missing:
            warnings.append(f"classes sans exemple d'entrainement : {', '.join(missing)}")
        present = [c for c in train_counts.values() if c > 0]
        if present:
            report["class_imbalance_ratio"] = round(max(present) / min(present), 2)
            if report["class_imbalance_ratio"] > 10:
                warnings.append(f"desequilibre de classes eleve (x{report['class_imbalance_ratio']})")

    report["ok"] = not errors
    return report


def resolved_data_yaml(yaml_path, out_dir) -> Path:
    """Ecrit un data.yaml temporaire avec des chemins absolus resolus.

    Utilise pour l'entrainement / l'evaluation : fonctionne quel que soit le
    contenu de data/raw/data.yaml (Roboflow, Colab, relatif) sans le modifier
    (data/raw est suivi par DVC).
    """
    cfg = read_data_yaml(yaml_path)
    out = {"names": class_names(cfg), "nc": int(cfg.get("nc", len(class_names(cfg))))}
    for split in ("train", "val", "test"):
        folder = resolve_split_dir(yaml_path, cfg, split)
        if folder is not None:
            out[split] = str(folder)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "data_resolved.yaml"
    target.write_text(yaml.safe_dump(out, sort_keys=True), encoding="utf-8")
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="params.yaml")
    ap.add_argument("--out", default="reports/data/dataset_stats.json")
    args = ap.parse_args(argv)

    params = load_params(args.config)
    yaml_path = get(params, "data.yaml_path", "data/raw/data.yaml")
    report = validate_dataset(yaml_path)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")

    for w in report["warnings"]:
        print(f"[WARN] {w}")
    for e in report["errors"]:
        print(f"[ERREUR] {e}")
    n_img = {k: v["images"] for k, v in report["splits"].items()}
    print(f"Jeu de donnees : {n_img} | classes={report['nc']} | ok={report['ok']}")

    if report["leakage"]["duplicates_across_splits"] and get(params, "data.fail_on_leakage", False):
        print("[ERREUR] fuite de donnees detectee et data.fail_on_leakage=true")
        return 1
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
