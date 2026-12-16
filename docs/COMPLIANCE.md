# Conformité aux cahiers des charges et scénario de démonstration

Légende : ✅ en place et testé · 🟡 en place, à finaliser avec les vraies données / l'infrastructure · ⬜ à faire par l'équipe.

## Cahier des charges MLOps (S. Gharsalli)

| # | Exigence | État | Où |
|---|---|---|---|
| 1 | Repo structuré (branches, .gitignore, README, `src/data/models/tests`) | ✅ | racine, `README.md` |
| 2 | EDA, DVC + remote, notebooks versionnés | ✅ EDA ; 🟡 remote local | `notebooks/01_eda.ipynb`, `data/raw.dvc` |
| 3 | Baseline + MLflow + **Model Registry** (staging/promotion) | ✅ code ; 🟡 baseline E0 CNN, runs réels | `src/models/train.py`, `register.py` |
| 3 | Validation croisée | ⬜ non retenue (coût YOLO) – jeu de test séparé sans fuite, à justifier à l'oral | `src/data/dataset.py` |
| 4 | `dvc.yaml` + `params.yaml` | ✅ | racine |
| 4 | Dockerfile d'entraînement | ✅ | `docker/Dockerfile.train` |
| 4 | Tests unitaires ML (données, modèle) | ✅ | `tests/unit/` |
| 5 | API FastAPI + Dockerfile optimisé (ONNX, multi-stage, non-root) | ✅ | `backend/` |
| 5 | Tests d'intégration API (endpoints, payload, latence) | ✅ | `backend/tests/` |
| 5 | Swagger / OpenAPI | ✅ | `/docs`, `docs/openapi.json` |
| 6 | Orchestration Prefect (réentraînement, ingestion, dépendances, erreurs) | ✅ | `src/orchestration/flows.py` |
| 7 | CI : lint + tests à chaque push | ✅ (à vérifier au premier push) | `.github/workflows/ci.yml` |
| 7 | CD : build Docker, staging puis prod | ✅ code ; 🟡 serveur + secrets | `docker-build.yml`, `deploy.yml` |
| 7 | CT : sur nouvelles données / dégradation | ✅ | `continuous-training.yml`, `flows.py` |
| 7 | Environnements dev / staging / prod | ✅ | `envs/`, `docker-compose*.yml` |
| 8 | Déploiement + registry Docker + rollback | ✅ code ; 🟡 hébergement | GHCR, `scripts/deploy.sh`, `rollback.yml` |
| 9 | Logs structurés, métriques, drift, alertes Prometheus + Grafana | ✅ | `backend/app/monitoring.py`, `src/monitoring/`, `configs/` |
| 9 | Procédure de réentraînement | ✅ | `docs/DEPLOYMENT.md` §7 |
| Livrables | Schéma d'architecture, guide de déploiement, doc API, rapport de monitoring | ✅ (tableau de performance à remplir) | `docs/` |
| Présentation | Démo live 10 min + slides (architecture, MLflow UI, Prefect UI) | ⬜ | voir scénario ci-dessous |

## Guide Deep Learning Avancé (H. Ghazouani)

| Exigence | État | Où |
|---|---|---|
| Arborescence `src/data/dataset.py`, `models/{architecture,train,evaluate}.py`, `utils/`, `backend/`, `frontend/`, `dvc.yaml` | ✅ | `src/` |
| Pas de données / poids dans Git | ✅ `.gitignore` + DVC | `.gitignore` |
| Pas de fuite de données | ✅ contrôle MD5 entre découpages, test + notebook | `validate_dataset`, `tests/unit/test_dataset.py` |
| Pas de pipeline « notebook seul » | ✅ scripts + `dvc repro` | `src/` |
| Comparaison de modèles (baseline vs YOLOv8n vs YOLOv8s) | 🟡 E1 en place ; ⬜ E0 (CNN) et E2 (`train.model: yolov8s.pt`) à lancer | `params.yaml` |
| Rapport technique LaTeX `rapport_technique.pdf` | ⬜ à rédiger | — |
| Soutenance technique | ⬜ | — |

> **Contradiction entre les deux sujets** : le guide DL demande une soutenance 100 % technique sans slides, le sujet MLOps demande des slides. À clarifier avec les deux enseignants ; en attendant, préparer les captures (MLflow UI, Prefect UI, Grafana) utilisables dans les deux cas.

## Ce qui n'a PAS pu être vérifié ici

* Les builds Docker et l'exécution réelle des workflows GitHub Actions (validés uniquement par `actionlint` et `docker compose config`).
* Le déploiement SSH vers un serveur réel.
* L'entraînement sur le vrai jeu de données Roboflow et les métriques réelles (les tests utilisent des données / modèles synthétiques).

## Scénario de démonstration (10 min)

| Min | Étape | Commande / écran |
|---|---|---|
| 0–1 | Contexte + architecture | `docs/ARCHITECTURE.md` (schéma) |
| 1–2 | Ingestion + versioning | `python -m src.orchestration.flows ingest` ; `dvc status` |
| 2–4 | Entraînement orchestré | `python -m src.orchestration.flows train` ; **UI Prefect** (flow, tâches, durées) |
| 4–5 | Suivi + registry | **UI MLflow** : comparer E1/E2, version `staging` → `production` |
| 5–6 | Déploiement | `docker compose --profile monitoring up -d` ; `./scripts/deploy.sh staging <sha>` |
| 6–8 | Prédiction | frontend http://localhost:3000 : upload puis webcam, mots ; Swagger `/docs` |
| 8–9 | Monitoring + drift | Grafana ; envoyer des images très sombres → `asl_drift_detected` = 1 → alerte |
| 9–10 | Boucle fermée | `flows continuous` → rapport de drift, réentraînement, promotion ou rejet par le gate ; rollback si besoin |
