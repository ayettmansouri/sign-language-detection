# Sign Language Detection — détection de la langue des signes en temps réel

Détection de l'alphabet ASL (26 lettres) par **YOLOv8** exporté en **ONNX**, servie par **FastAPI**, avec interface **React** (upload + webcam) et un cycle **MLOps** complet : DVC, MLflow (tracking + Model Registry), Prefect, GitHub Actions (CI/CD/CT), Docker, Prometheus / Grafana et détection de drift.

Projet du module *Deep Learning Avancé + MLOps* — TEK-UP 2026-27.
**Équipe** : MANSOURI Ayett · MEZNED Mohamed Haroun — Encadrement : H. Ghazouani (DL), S. Gharsalli (MLOps).

## Démarrage rapide

```bash
git clone https://github.com/ayettmansouri/sign-language-detection.git && cd sign-language-detection
pip install -r requirements.txt && dvc pull          # données + poids
docker compose up --build                            # API http://localhost:8000/docs · UI http://localhost:3000
```

Pipeline complet en une commande : `dvc repro`. Guide détaillé : [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Architecture

Schéma Mermaid et choix techniques : [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

```
Roboflow → data/raw (DVC) → prepare → train (MLflow) → export ONNX → evaluate + quality gate
                                                              │
                                   MLflow Registry (staging → production) ── models/best.onnx
                                                              │
                      React (nginx) ──► FastAPI + ONNX Runtime ──► logs JSONL (sans image)
                                              │                          │
                                         /metrics ──► Prometheus ◄── drift-exporter (PSI + KS)
                                                          ├─► Grafana
                                                          └─► Alertmanager ─► (CT Prefect)
```

## Structure du dépôt

```
.github/workflows/   ci, docker-build, deploy, rollback, continuous-training
backend/             API FastAPI (inférence ONNX vectorisée, monitoring) + tests + Dockerfile
frontend/            React 18 + Vite + Tailwind (upload, webcam, canvas, vote temporel, mots)
src/data/            ingestion Roboflow, validation du dataset (fuite, labels, déséquilibre)
src/models/          architecture, train, export, evaluate, gate, register (MLflow Registry)
src/monitoring/      détection de drift (PSI/KS), rapport HTML, exporteur Prometheus
src/orchestration/   flows Prefect : ingestion, entraînement, monitoring, entraînement continu
src/utils/           config, provenance (git/DVC), données synthétiques pour les tests
tests/               tests unitaires et d'intégration (ML, registry, drift, flows, déploiement)
configs/             Prometheus, règles d'alerte, Alertmanager, Grafana (provisioning + dashboard)
docker/              Dockerfile d'entraînement et d'exporteur de drift
envs/                dev / staging / prod
scripts/             smoke_test.py, deploy.sh (rollback automatique)
notebooks/           01_eda.ipynb, train_sign_detection.ipynb (Colab)
docs/                architecture, déploiement, monitoring, API, conformité, rapports
dvc.yaml params.yaml docker-compose.yml docker-compose.deploy.yml
```

## Utilisation

| Besoin | Commande |
|---|---|
| Reproduire le pipeline | `dvc repro` |
| Tout orchestrer (Prefect) | `python -m src.orchestration.flows train` |
| Nouvelles données | `ROBOFLOW_API_KEY=… python -m src.orchestration.flows ingest` |
| Registry | `python -m src.models.register register \| promote \| rollback \| status` |
| Rapport de drift | `python -m src.monitoring.drift` → `reports/monitoring/drift_report.html` |
| Réentraînement conditionnel | `python -m src.orchestration.flows continuous [--force]` |
| Service + monitoring | `docker compose --profile monitoring up -d` (Grafana :3001, Prometheus :9090) |
| Déployer / rollback | `./scripts/deploy.sh staging <sha>` |

Tous les hyperparamètres et seuils sont dans [`params.yaml`](params.yaml) (suivis par DVC).

## Tests et qualité

```bash
pip install -r backend/requirements-dev.txt -r requirements-ci.txt
pytest backend/tests          # API : endpoints, payload, latence, erreurs (modèle ONNX factice)
pytest tests                  # ML, registry, drift, flows Prefect, déploiement/rollback
flake8 backend src tests scripts && black --check backend src tests scripts
cd frontend && npm ci && npm run lint && npm test && npm run build
RUN_PIPELINE_SMOKE=1 YOLO_WEIGHTS=yolov8n.pt pytest tests/integration/test_pipeline_smoke.py   # pipeline réel (lent)
```

Les tests n'ont besoin ni du dataset ni des poids : ils utilisent un jeu et un modèle ONNX synthétiques.

## Données

[American Sign Language Letters (Roboflow)](https://public.roboflow.com/object-detection/american-sign-language-letters) — 26 classes, format YOLO. Données et poids sont versionnés par **DVC** (jamais dans Git). La clé API Roboflow se fournit par la variable `ROBOFLOW_API_KEY` ; **ne jamais la committer**.

## Contribuer

Branches `feature/*` → pull request vers `main` (protégée) ; la CI doit être verte. Répartition : voir `docs/PROGRESS_*.md`.

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Déploiement](docs/DEPLOYMENT.md) · [Monitoring](docs/MONITORING.md) · [API](docs/API.md) · [Conformité & démo](docs/COMPLIANCE.md)
