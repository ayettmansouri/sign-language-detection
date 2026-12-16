"""Importe dans le MLflow local un entrainement fait sur Colab (cree le run + run_info.json)."""

import json
from pathlib import Path

import mlflow

from src.utils.config import get, load_params, tracking_uri
from src.utils.provenance import dvc_md5, git_sha

params = load_params("params.yaml")
train = params["train"]
mlflow.set_tracking_uri(tracking_uri(params))
mlflow.set_experiment(get(params, "mlflow.experiment_name", "sign-language-pipeline"))

info = json.loads(Path("models/model_info.json").read_text(encoding="utf-8"))

with mlflow.start_run(run_name=train["run_name"]) as run:
    mlflow.set_tags(
        {"git_sha": git_sha(), "data_md5": dvc_md5() or "unknown", "pipeline_stage": "train", "source": "colab"}
    )
    mlflow.log_params({f"train.{k}": v for k, v in train.items()})
    mlflow.log_metric("best_map50", info["map50"])
    mlflow.log_artifact(train.get("output_model", "models/best.pt"), "weights")

Path("reports/train").mkdir(parents=True, exist_ok=True)
Path("reports/train/run_info.json").write_text(
    json.dumps(
        {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "run_name": train["run_name"],
            "git_sha": git_sha(),
            "data_md5": dvc_md5(),
        },
        indent=2,
    ),
    encoding="utf-8",
)
print("run importé :", run.info.run_id)
