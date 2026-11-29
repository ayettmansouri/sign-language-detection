"""Tracabilite : version du code (git) et des donnees (DVC) pour chaque run."""

import subprocess
from pathlib import Path
from typing import Optional

import yaml


def git_sha(cwd: Optional[str] = None) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def dvc_md5(dvc_file: str = "data/raw.dvc") -> Optional[str]:
    """Hash DVC du jeu de donnees (outs[0].md5 du fichier .dvc)."""
    p = Path(dvc_file)
    if not p.is_file():
        return None
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return data["outs"][0]["md5"]
    except (KeyError, IndexError, TypeError, yaml.YAMLError):
        return None
