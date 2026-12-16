# Guide de déploiement pas à pas

## 0. Prérequis

Python 3.11, Docker + Docker Compose v2, Git, Node 20 (développement du frontend), un compte GitHub (GHCR + Actions).

## 1. Installation locale (développement)

```bash
git clone https://github.com/ayettmansouri/sign-language-detection.git && cd sign-language-detection
python -m venv .venv && source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
dvc pull                                                    # données + poids (remote DVC local)
```

## 2. Reproduire le pipeline (une seule commande)

> **Migration à faire une seule fois** : `models/best.pt` et `models/best.onnx` sont désormais des *sorties du pipeline* (`dvc.yaml`). Ils ne doivent donc plus être suivis par les anciens fichiers `.dvc`, sinon DVC refuse de tourner (« output is specified in … overlapping »).
> ```bash
> dvc remove models/best.pt.dvc models/best.onnx.dvc     # garde les fichiers, supprime le suivi isolé
> git add -A && git commit -m "chore: models are now pipeline outputs"
> ```
> `data/raw.dvc` reste inchangé (les données sont une *dépendance* du pipeline). Le premier `dvc repro` réentraîne le modèle (50 epochs : à lancer sur GPU / Colab), puis `dvc push` et commit de `dvc.lock`.


```bash
dvc repro            # prepare → train → export → evaluate  (rejoue uniquement ce qui a changé)
dvc metrics show     # reports/metrics.json
mlflow ui            # http://localhost:5000 : runs, courbes, comparaison
```

Équivalent orchestré (avec registry) : `python -m src.orchestration.flows train` puis l'UI Prefect (`prefect server start`, http://localhost:4200).
Nouvelles données : `ROBOFLOW_API_KEY=... python -m src.orchestration.flows ingest`.

Registry : `python -m src.models.register register | promote | rollback | status`.

## 3. Lancer le service (dev)

```bash
docker compose up --build                     # API :8000 (Swagger /docs), frontend :3000
docker compose --profile monitoring up -d     # + drift-exporter, Prometheus :9090, Alertmanager :9093, Grafana :3001
docker compose --profile mlops up -d          # + MLflow :5000, Prefect :4200
docker compose --profile train run --rm trainer   # entraînement ponctuel dans un conteneur
```

`models/best.onnx` (et `models/model_info.json`) doivent exister (`dvc pull`). Sans modèle, l'API répond 503 et `/health` indique `model_loaded: false`.
Grafana : `admin` / `$GRAFANA_PASSWORD` (défaut `admin`, **à changer** hors développement) → dossier « Sign Language ».

## 4. Environnements

| Env | Fichier | Images | Ports | Déclenchement |
|---|---|---|---|---|
| dev | `envs/dev.env` | construites localement | 8000 / 3000 | manuel |
| staging | `envs/staging.env` | GHCR (tag = SHA) | 8100 / 3100 | automatique après build sur `main` |
| prod | `envs/prod.env` | GHCR (tag = SHA) | 8000 / 80 | manuel + approbation |

Adapter `REGISTRY`, `VITE_API_URL` et `CORS_ORIGINS` aux vrais noms d'hôte avant le premier déploiement.

## 5. Mise en place du CI/CD (une fois)

1. **Registry** : les images vont sur `ghcr.io/<propriétaire>/asl-{backend,frontend,drift}` via `GITHUB_TOKEN` (rien à configurer ; rendre les paquets lisibles par le serveur ou faire `docker login ghcr.io` dessus).
2. **Environnements GitHub** (Settings → Environments) : créer `staging` et `production`; sur `production`, ajouter des *Required reviewers*.
3. **Secrets** : `DEPLOY_SSH_KEY`, `DEPLOY_USER`, `STAGING_HOST`, `PROD_HOST`, et pour le CT `MLFLOW_TRACKING_URI`. Variable de dépôt optionnelle : `CT_RUNNER` (runner auto-hébergé ayant accès aux données DVC, au GPU **et au journal `logs/predictions.jsonl`** : sans lui, le contrôle de drift du CT ne voit aucune prédiction et ne réentraîne que sur `force`), `VITE_API_URL`.
4. **Serveur** : installer Docker, cloner le dépôt dans `/opt/sign-language`, déposer `models/` (ou `dvc pull`).
5. Protéger `main` : exiger le job CI et une revue.

## 6. Déployer et revenir en arrière

```bash
./scripts/deploy.sh staging a1b2c3d      # pull + up + smoke test ; rollback automatique si échec
python scripts/smoke_test.py http://localhost:8100
```

Stratégie de **rollback** :

| Niveau | Mécanisme |
|---|---|
| Image Docker | `deploy.sh` mémorise le dernier tag sain dans `.deploy/<env>.tag` ; si le smoke test (`/health`, `/predict`, `/metrics`) échoue, il redéploie ce tag. Manuel : workflow **Rollback** (GitHub Actions). |
| Modèle | `python -m src.models.register rollback [--to-version N]` remet l'alias `production` sur la version précédente ayant passé le gate ; puis redémarrer l'API. |
| Données / poids | `git checkout <commit> -- *.dvc && dvc checkout`. |

## 7. Mise à jour du modèle (réentraînement)

1. Drift détecté (alerte Grafana/Prometheus) ou nouvelles données → `continuous-training.yml` (ou `python -m src.orchestration.flows continuous`).
2. Le flow réentraîne, évalue sur le jeu de test, applique le **quality gate**, enregistre la version (`staging`) et ne la promeut en `production` que si mAP@0.5 ≥ celui de la production + `gate.min_improvement`.
3. Publier les nouveaux poids : `dvc add models/best.onnx && dvc push && git commit`, puis déployer (étape 6).

## Dépannage

| Symptôme | Piste |
|---|---|
| `/predict` → 503 | `models/best.onnx` absent : `dvc pull` |
| CORS bloqué dans le navigateur | ajouter l'origine à `CORS_ORIGINS` |
| Grafana vide | vérifier http://localhost:9090/targets (jobs `asl-backend`, `asl-drift`) |
| `asl_drift_data_ready` = 0 | moins de `monitoring.min_samples` (100) prédictions ou `reference.json` absent |
| `dvc push` : « app bloquée » (Google Drive) | utiliser le remote local (`dvc remote add -d local ...`) |
