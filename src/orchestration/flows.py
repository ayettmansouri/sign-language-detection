"""Orchestration Prefect : pipeline d'entrainement, controle de drift et reentrainement continu (CT).

Flows :
  * training_pipeline   : validation donnees -> entrainement -> export ONNX -> evaluation + quality gate
                          -> enregistrement (staging) -> promotion (production) si meilleur ;
  * ingestion_flow      : telecharge de nouvelles donnees, les versionne (DVC) et les valide ;
  * monitoring_flow     : calcule le rapport de drift sur le journal de production ;
  * continuous_training : monitoring_flow ; si reentrainement recommande -> training_pipeline.

Gestion des erreurs : chaque tache est tracee par Prefect (etat, logs, duree) ; seules les taches
exposees a des pannes transitoires (MLflow) ont des `retries`. Un modele qui echoue au quality gate
n'est PAS une erreur technique : le flow se termine avec le statut "rejected".

Usage :
  python -m src.orchestration.flows ingest                # nouvelles donnees (ROBOFLOW_API_KEY requis)
  python -m src.orchestration.flows train                 # un entrainement
  python -m src.orchestration.flows check-drift
  python -m src.orchestration.flows continuous [--force]
  python -m src.orchestration.flows serve --cron "0 3 * * *"   # planifie le CT (processus long)
"""

import argparse
import sys
from typing import Optional

from prefect import flow, get_run_logger, task

from src.data import dataset as dataset_stage
from src.data import ingest as ingest_stage
from src.models import evaluate as evaluate_stage
from src.models import export as export_stage
from src.models import register as register_stage
from src.models import train as train_stage
from src.monitoring.drift import run_check
from src.utils.config import load_params


class PipelineError(RuntimeError):
    """Echec technique d'une etape (different d'un modele refuse par le quality gate)."""


@task(name="validate-data")
def validate_data(config: str) -> dict:
    if dataset_stage.main(["--config", config]) != 0:
        raise PipelineError("validation du jeu de donnees echouee (voir reports/data/dataset_stats.json)")
    return {"ok": True}


@task(name="ingest-data", retries=2, retry_delay_seconds=30)
def ingest_data(config: str, add_to_dvc: bool) -> dict:
    return ingest_stage.ingest(load_params(config), add_to_dvc=add_to_dvc)


@task(name="train")
def train_model(config: str) -> dict:
    return train_stage.run_training(load_params(config))


@task(name="export-onnx")
def export_model(config: str) -> dict:
    return export_stage.export_onnx(load_params(config))


@task(name="evaluate")
def evaluate_model(config: str) -> dict:
    return evaluate_stage.evaluate(load_params(config))


@task(name="register", retries=2, retry_delay_seconds=10)
def register_model(config: str) -> dict:
    return register_stage.register(load_params(config))


@task(name="promote", retries=2, retry_delay_seconds=10)
def promote_model(config: str) -> dict:
    return register_stage.promote(load_params(config))


@task(name="drift-check")
def drift_check(config: str) -> dict:
    report, paths = run_check(load_params(config))
    report["report_html"] = paths["html"]
    return report


@flow(name="training-pipeline", log_prints=True)
def training_pipeline(config: str = "params.yaml", promote: bool = True) -> dict:
    """Pipeline complet. Retourne un resume : status = promoted | staged | rejected."""
    log = get_run_logger()
    validate_data(config)
    train_model(config)
    export_model(config)
    metrics = evaluate_model(config)
    gate = metrics["gate"]
    if not gate["passed"]:
        log.warning("Quality gate refuse : %s", "; ".join(gate["failures"]))
        registration = register_model(config)  # tracee (gate=failed) mais jamais promue
        return {
            "status": "rejected",
            "metrics": _brief(metrics),
            "failures": gate["failures"],
            "registration": registration,
        }

    registration = register_model(config)
    result = {"status": "staged", "metrics": _brief(metrics), "registration": registration}
    if promote:
        promotion = promote_model(config)
        result["promotion"] = promotion
        if promotion.get("promoted"):
            result["status"] = "promoted"
    log.info("Pipeline termine : %s", result["status"])
    return result


@flow(name="data-ingestion", log_prints=True)
def ingestion_flow(config: str = "params.yaml", add_to_dvc: bool = True) -> dict:
    """Ingestion de nouvelles donnees : telechargement -> versionnement DVC -> validation (fuite, labels)."""
    info = ingest_data(config, add_to_dvc)
    validate_data(config)
    print(f"donnees ingerees et validees : {info}")
    return info


@flow(name="monitoring", log_prints=True)
def monitoring_flow(config: str = "params.yaml") -> dict:
    report = drift_check(config)
    print(f"statut={report['status']} echantillons={report['n_samples']} alertes={report['alerts']}")
    return report


@flow(name="continuous-training", log_prints=True)
def continuous_training(config: str = "params.yaml", force: bool = False) -> dict:
    """Reentraine uniquement si le drift le justifie (ou si `force`)."""
    report = monitoring_flow(config)
    if not (force or report.get("retrain_recommended")):
        return {"action": "none", "drift_status": report["status"]}
    result = training_pipeline(config)
    return {"action": "retrained", "drift_status": report["status"], "result": result}


def _brief(metrics: dict) -> dict:
    return {k: metrics.get(k) for k in ("map50", "map50_95", "latency_ms_p95")}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["ingest", "train", "check-drift", "continuous", "serve"])
    ap.add_argument("--config", default="params.yaml")
    ap.add_argument("--force", action="store_true", help="continuous : reentraine meme sans drift")
    ap.add_argument("--no-promote", action="store_true")
    ap.add_argument("--cron", default="0 3 * * *", help="serve : expression cron du controle de CT")
    args = ap.parse_args(argv)

    if args.command == "ingest":
        ingestion_flow(args.config)
        return 0
    if args.command == "train":
        out = training_pipeline(args.config, promote=not args.no_promote)
        print(out["status"])
        return 1 if out["status"] == "rejected" else 0
    if args.command == "check-drift":
        monitoring_flow(args.config)
        return 0
    if args.command == "continuous":
        continuous_training(args.config, force=args.force)
        return 0
    continuous_training.serve(name="continuous-training-nightly", cron=args.cron, parameters={"config": args.config})
    return 0


if __name__ == "__main__":
    sys.exit(main())
