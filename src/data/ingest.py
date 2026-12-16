"""Ingestion de (nouvelles) donnees depuis Roboflow, puis versionnement DVC.

La cle d'API n'est JAMAIS ecrite dans le code : variable d'environnement
ROBOFLOW_API_KEY (ou secret Colab / secret CI).

Usage :  ROBOFLOW_API_KEY=... python -m src.data.ingest --config params.yaml
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

from src.utils.config import get, load_params


def fix_data_yaml_paths(yaml_path) -> dict:
    """Remplace les chemins Roboflow par des chemins relatifs au dossier du dataset."""
    p = Path(yaml_path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    cfg["train"], cfg["val"], cfg["test"] = "train/images", "valid/images", "test/images"
    cfg.pop("path", None)
    p.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
    return cfg


def download_roboflow(params: dict, api_key: str, dest: str) -> None:
    from roboflow import Roboflow  # import tardif : dependance optionnelle

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(get(params, "data.roboflow.workspace")).project(get(params, "data.roboflow.project"))
    project.version(int(get(params, "data.roboflow.version"))).download("yolov8", location=dest)


def ingest(params: dict, api_key: str = None, add_to_dvc: bool = True) -> dict:
    api_key = api_key or os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("ROBOFLOW_API_KEY non defini (ne jamais ecrire la cle dans le code)")
    dest = str(Path(get(params, "data.yaml_path", "data/raw/data.yaml")).parent)
    download_roboflow(params, api_key, dest)
    fix_data_yaml_paths(Path(dest) / "data.yaml")
    if add_to_dvc:
        subprocess.run(["dvc", "add", dest], check=True)
    return {"dest": dest, "version": get(params, "data.roboflow.version")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="params.yaml")
    ap.add_argument("--no-dvc", action="store_true")
    args = ap.parse_args(argv)
    print(ingest(load_params(args.config), add_to_dvc=not args.no_dvc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
