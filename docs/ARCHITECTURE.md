# Architecture du système

Détection de la langue des signes (alphabet ASL) en temps réel : YOLOv8 → ONNX → FastAPI → React, avec un cycle MLOps complet.

## Vue d'ensemble

```mermaid
flowchart LR
  subgraph DATA[Données]
    RF[Roboflow<br/>ASL Letters] -->|src/data/ingest.py| RAW[data/raw<br/>versionné DVC]
  end

  subgraph TRAIN[Pipeline reproductible - dvc.yaml / Prefect]
    RAW --> P[prepare<br/>validation + fuite] --> T[train<br/>YOLOv8n + MLflow] --> X[export<br/>ONNX] --> E[evaluate<br/>test + latence + gate]
    PRM[params.yaml] -.-> P & T & X & E
  end

  E -->|métriques, gate| MLF[(MLflow<br/>tracking + Model Registry)]
  E -->|reference.json| DRIFT
  MLF -->|alias staging → production| MODELS[models/best.onnx<br/>versionné DVC]

  subgraph SERVE[Service - docker compose]
    MODELS --> API[FastAPI<br/>ONNX Runtime]
    UI[React + nginx] -->|POST /predict| API
    API -->|JSONL sans image| LOGS[(logs/predictions.jsonl)]
  end

  subgraph MON[Monitoring]
    API -->|/metrics| PROM[Prometheus]
    LOGS --> DRIFT[drift-exporter<br/>PSI + KS]
    DRIFT -->|/metrics| PROM
    PROM --> GRAF[Grafana]
    PROM --> AM[Alertmanager]
  end

  AM -.->|alerte drift, à brancher| CT[Prefect: continuous_training]
  CT -.->|réentraîne si nécessaire| TRAIN
```

## Cycle CI/CD/CT

```mermaid
flowchart LR
  PR[Push / PR] --> CI[ci.yml<br/>flake8, black, pytest, ESLint, build,<br/>docker compose config, promtool, actionlint]
  CI --> MAIN[merge sur main] --> BUILD[docker-build.yml<br/>images → GHCR, tag = SHA]
  BUILD --> STG[deploy.yml: staging<br/>deploy.sh + smoke test]
  STG -->|approbation manuelle| PROD[deploy.yml: production]
  STG -. échec .-> RB1[rollback auto<br/>tag précédent]
  PROD -. échec .-> RB2[rollback auto<br/>tag précédent]
  CTW[continuous-training.yml<br/>cron / manuel / drift-alert] --> FLOW[Prefect continuous_training] --> REG[register → staging → promotion si meilleur]
```

## Composants

| Composant | Rôle | Emplacement |
|---|---|---|
| Données | Jeu YOLO (26 classes), versionné par DVC, validé (fuite MD5, labels, déséquilibre) | `data/`, `src/data/` |
| Pipeline | `prepare → train → export → evaluate`, paramétré par `params.yaml` | `dvc.yaml`, `src/models/` |
| Tracking | Hyperparamètres, métriques par epoch, poids, `git_sha`, hash des données | MLflow (`mlruns/`) |
| Registry | Versions `sign-language-yolov8`, alias `staging` / `production`, rollback | `src/models/register.py` |
| Quality gate | mAP@0.5 ≥ 0,90, mAP@0.5:0.95 ≥ 0,65, latence p95 ≤ 100 ms | `src/models/gate.py`, `params.yaml` |
| API | FastAPI async, ONNX Runtime, post-traitement vectorisé, Swagger | `backend/app/` |
| Frontend | Upload + canvas, webcam, vote temporel, historique, construction de mots | `frontend/` |
| Orchestration | Flows Prefect : ingestion, entraînement, monitoring, CT | `src/orchestration/flows.py` |
| Monitoring | Logs JSON, métriques Prometheus, drift PSI/KS, alertes, dashboard Grafana | `backend/app/monitoring.py`, `src/monitoring/`, `configs/` |
| CI/CD/CT | GitHub Actions, GHCR, déploiement + rollback | `.github/workflows/`, `scripts/deploy.sh` |

## Choix techniques et justification

- **YOLOv8n** : détecteur mono-étage pré-entraîné COCO, 3,2 M de paramètres → latence CPU compatible avec le temps réel (ENF-01). La variante `yolov8s` (E2) sert de comparaison.
- **ONNX Runtime** pour l'inférence : image Docker sans PyTorch (beaucoup plus légère qu'une image `ultralytics`), même moteur utilisé pour mesurer la latence dans le quality gate (ce qui est testé = ce qui est servi).
- **Alias MLflow** (`staging`, `production`) plutôt que les « stages » dépréciés.
- **Drift maison (PSI + KS)** au lieu d'Evidently : sans étiquettes en production, on surveille la luminosité des images, la confiance du modèle et le taux « aucune détection » ; l'implémentation est courte, testée, et exporte directement vers Prometheus.
- **Confidentialité (ENF-07)** : le journal de prédictions ne contient **aucune image**, seulement des statistiques (luminosité, confiance, label, latence).
- **Rollback à deux niveaux** : image Docker (`deploy.sh` revient au tag précédent si le smoke test échoue) et modèle (`register.py rollback` remet l'alias `production` sur la version précédente valide).

## Limites connues

- Pas d'étiquettes en production : le drift concerne les entrées et les prédictions, pas la précision réelle.
- La validation croisée k-fold n'est pas appliquée (coût d'entraînement YOLO) : évaluation sur un jeu de test séparé sans fuite.
- Le serveur de déploiement (SSH) et le runner d'entraînement (données DVC locales) sont à fournir par l'équipe.
