"""MLflow Model Registry : enregistrement, staging, promotion en production et rollback.

Cycle de vie d'un modele :
  1. `register`  : enregistre la version (poids .pt + .onnx du run d'entrainement) avec ses metriques ;
                   si le quality gate est valide -> alias `staging`, sinon version marquee `gate=failed` ;
  2. `promote`   : la version `staging` devient `production` seulement si elle est au moins aussi bonne
                   (mAP@0.5 + min_improvement) que le modele de production actuel ;
  3. `rollback`  : `production` revient a la version precedente (la derniere ayant passe le gate).

On utilise les ALIAS MLflow (`staging`, `production`) : les « stages » sont deprecies depuis MLflow 2.9.

Usage :
  python -m src.models.register register   [--config params.yaml]
  python -m src.models.register promote
  python -m src.models.register rollback [--to-version 3]
  python -m src.models.register status
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.utils.config import get, load_params, tracking_uri

RUN_INFO = "reports/train/run_info.json"
METRICS = "reports/metrics.json"
REGISTRATION_INFO = "reports/registry/last_registration.json"


def make_client(params: dict) -> MlflowClient:
    uri = tracking_uri(params)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def _alias_version(client: MlflowClient, name: str, alias: str):
    """Version portant l'alias, ou None."""
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def _ensure_model(client: MlflowClient, name: str) -> None:
    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(name, description="YOLOv8 - detection de l'alphabet de la langue des signes")


def register(
    params: dict, client: Optional[MlflowClient] = None, run_info: Optional[dict] = None, metrics: Optional[dict] = None
) -> dict:
    """Enregistre le dernier modele entraine et le place en staging s'il passe le quality gate."""
    client = client or make_client(params)
    name = get(params, "registry.model_name", "sign-language-yolov8")
    staging_alias = get(params, "registry.staging_alias", "staging")

    run_info = run_info or json.loads(Path(RUN_INFO).read_text(encoding="utf-8"))
    metrics = metrics or json.loads(Path(METRICS).read_text(encoding="utf-8"))
    run_id = run_info["run_id"]

    # les fichiers .onnx et model_info.json sont produits apres l'entrainement : on les rattache au run
    for extra in (get(params, "export.output_onnx", "models/best.onnx"), "models/model_info.json"):
        if Path(extra).is_file():
            client.log_artifact(run_id, extra, "weights")

    gate = metrics.get("gate", {})
    tags = {
        "map50": str(metrics.get("map50")),
        "map50_95": str(metrics.get("map50_95")),
        "latency_ms_p95": str(metrics.get("latency_ms_p95")),
        "gate": "passed" if gate.get("passed") else "failed",
        "git_sha": str(run_info.get("git_sha")),
        "data_md5": str(run_info.get("data_md5")),
    }
    _ensure_model(client, name)
    version = client.create_model_version(name=name, source=f"runs:/{run_id}/weights", run_id=run_id, tags=tags)

    result = {
        "model_name": name,
        "version": int(version.version),
        "run_id": run_id,
        "gate_passed": bool(gate.get("passed")),
    }
    if gate.get("passed"):
        client.set_registered_model_alias(name, staging_alias, version.version)
        result["alias"] = staging_alias
    else:
        result["alias"] = None
        result["gate_failures"] = gate.get("failures", [])

    Path(REGISTRATION_INFO).parent.mkdir(parents=True, exist_ok=True)
    Path(REGISTRATION_INFO).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _metric(version, key: str = "map50") -> Optional[float]:
    try:
        return float(version.tags.get(key))
    except (TypeError, ValueError):
        return None


def promote(params: dict, client: Optional[MlflowClient] = None) -> dict:
    """Promotion staging -> production (decision explicite et justifiee)."""
    client = client or make_client(params)
    name = get(params, "registry.model_name", "sign-language-yolov8")
    staging_alias = get(params, "registry.staging_alias", "staging")
    prod_alias = get(params, "registry.production_alias", "production")
    min_gain = float(get(params, "gate.min_improvement", 0.0))

    staging = _alias_version(client, name, staging_alias)
    if staging is None:
        return {"promoted": False, "reason": f"aucune version avec l'alias '{staging_alias}'"}
    current = _alias_version(client, name, prod_alias)
    if current is not None and int(current.version) == int(staging.version):
        return {"promoted": False, "reason": "cette version est deja en production", "version": int(staging.version)}

    new_score = _metric(staging)
    if new_score is None:
        return {"promoted": False, "reason": "mAP@0.5 inconnu pour la version staging", "version": int(staging.version)}
    if current is not None:
        old_score = _metric(current)
        if old_score is not None and new_score < old_score + min_gain:
            return {
                "promoted": False,
                "reason": f"mAP@0.5 {new_score:.4f} < production {old_score:.4f} + {min_gain}",
                "version": int(staging.version),
                "production_version": int(current.version),
            }

    client.set_registered_model_alias(name, prod_alias, staging.version)
    return {
        "promoted": True,
        "version": int(staging.version),
        "previous_production": int(current.version) if current is not None else None,
        "map50": new_score,
    }


def rollback(params: dict, client: Optional[MlflowClient] = None, to_version: Optional[int] = None) -> dict:
    """Remet `production` sur une version anterieure (par defaut : la precedente ayant passe le gate)."""
    client = client or make_client(params)
    name = get(params, "registry.model_name", "sign-language-yolov8")
    prod_alias = get(params, "registry.production_alias", "production")

    current = _alias_version(client, name, prod_alias)
    if to_version is None:
        if current is None:
            return {"rolled_back": False, "reason": "aucune version en production"}
        candidates = [
            v
            for v in client.search_model_versions(f"name='{name}'")
            if int(v.version) < int(current.version) and v.tags.get("gate") == "passed"
        ]
        if not candidates:
            return {"rolled_back": False, "reason": "aucune version anterieure valide"}
        to_version = max(int(v.version) for v in candidates)
    else:
        try:
            client.get_model_version(name, str(to_version))
        except MlflowException:
            return {"rolled_back": False, "reason": f"version {to_version} inconnue"}

    client.set_registered_model_alias(name, prod_alias, str(to_version))
    return {
        "rolled_back": True,
        "from_version": int(current.version) if current is not None else None,
        "to_version": int(to_version),
    }


def status(params: dict, client: Optional[MlflowClient] = None) -> dict:
    client = client or make_client(params)
    name = get(params, "registry.model_name", "sign-language-yolov8")
    out = {"model_name": name, "versions": [], "aliases": {}}
    try:
        versions = client.search_model_versions(f"name='{name}'")
    except MlflowException:
        return out
    for alias_key in ("staging_alias", "production_alias"):
        alias = get(params, f"registry.{alias_key}")
        v = _alias_version(client, name, alias)
        out["aliases"][alias] = int(v.version) if v is not None else None
    for v in sorted(versions, key=lambda x: int(x.version)):
        out["versions"].append(
            {
                "version": int(v.version),
                "map50": _metric(v),
                "gate": v.tags.get("gate"),
                "git_sha": v.tags.get("git_sha"),
            }
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["register", "promote", "rollback", "status"])
    ap.add_argument("--config", default="params.yaml")
    ap.add_argument("--to-version", type=int, default=None)
    args = ap.parse_args(argv)
    params = load_params(args.config)
    if args.action == "register":
        result = register(params)
    elif args.action == "promote":
        result = promote(params)
    elif args.action == "rollback":
        result = rollback(params, to_version=args.to_version)
    else:
        result = status(params)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
