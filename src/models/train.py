"""Etape DVC `train` : fine-tuning YOLOv8 + suivi MLflow.

Chaque run enregistre : hyperparametres (params.yaml), version du code (git) et des
donnees (hash DVC), courbes par epoch, poids et graphiques.

Usage :  python -m src.models.train --config params.yaml
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import mlflow

from src.data.dataset import resolved_data_yaml
from src.utils.config import get, load_params, tracking_uri
from src.utils.provenance import dvc_md5, git_sha

RUN_INFO = "reports/train/run_info.json"


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def sanitize_metric(name: str) -> str:
    """MLflow n'accepte pas les parentheses : metrics/mAP50(B) -> metrics/mAP50B."""
    return name.strip().replace("(", "").replace(")", "")


def read_results_csv(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(f)]


def run_training(params: dict, yolo_cls=None) -> dict:
    train = params["train"]
    mlflow.set_tracking_uri(tracking_uri(params))
    mlflow.set_experiment(get(params, "mlflow.experiment_name", "sign-language-pipeline"))

    data_yaml = resolved_data_yaml(get(params, "data.yaml_path", "data/raw/data.yaml"), "runs/_resolved")
    if yolo_cls is None:
        from ultralytics import YOLO as yolo_cls  # noqa: N811 - import tardif (dependance lourde)

    project_dir = Path(train["project_dir"]).resolve()
    with mlflow.start_run(run_name=train["run_name"]) as run:
        mlflow.set_tags({"git_sha": git_sha(), "data_md5": dvc_md5() or "unknown", "pipeline_stage": "train"})
        mlflow.log_params(flatten({"train": train, "data": {"yaml_path": get(params, "data.yaml_path")}}))

        model = yolo_cls(train["model"])
        kwargs = dict(
            data=str(data_yaml),
            imgsz=train["imgsz"],
            epochs=train["epochs"],
            batch=train["batch"],
            seed=train["seed"],
            workers=train.get("workers", 4),
            project=str(project_dir),
            name=train["run_name"],
            exist_ok=True,
            plots=True,
        )
        if train.get("device"):
            kwargs["device"] = train["device"]
        model.train(**kwargs)

        trainer = getattr(model, "trainer", None)
        run_dir = Path(getattr(trainer, "save_dir", project_dir / train["run_name"]))
        best = run_dir / "weights" / "best.pt"
        if not best.is_file():
            raise FileNotFoundError(f"poids introuvables : {best}")

        out_model = Path(train.get("output_model", "models/best.pt"))
        out_model.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, out_model)

        report_dir = Path(RUN_INFO).parent
        report_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        if (run_dir / "results.csv").is_file():
            shutil.copy(run_dir / "results.csv", report_dir / "results.csv")
            rows = read_results_csv(run_dir / "results.csv")
        for png in list(run_dir.glob("*.png")):
            shutil.copy(png, report_dir / png.name)

        for row in rows:
            step = int(float(row.get("epoch", 0)))
            metrics = {}
            for k, v in row.items():
                if k in ("epoch", "time") or v in ("", None):
                    continue
                try:
                    metrics[sanitize_metric(k)] = float(v)
                except ValueError:
                    continue
            mlflow.log_metrics(metrics, step=step)
        if rows:
            best_row = max(rows, key=lambda r: float(r.get("metrics/mAP50(B)", 0) or 0))
            mlflow.log_metric("best_map50", float(best_row.get("metrics/mAP50(B)", 0) or 0))
            mlflow.log_metric("best_epoch", float(best_row.get("epoch", 0)))

        mlflow.log_artifact(str(out_model), "weights")
        mlflow.log_artifacts(str(report_dir), "train")

        info = {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "run_name": train["run_name"],
            "git_sha": git_sha(),
            "data_md5": dvc_md5(),
        }
        Path(RUN_INFO).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="params.yaml")
    args = ap.parse_args(argv)
    info = run_training(load_params(args.config))
    print(f"Entrainement termine. run_id={info['run_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
