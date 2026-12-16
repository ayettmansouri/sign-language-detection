# Monitoring et performance du modèle

## Ce qui est surveillé

| Couche | Signal | Source | Alerte |
|---|---|---|---|
| Service | disponibilité, taux 5xx, latence p95 de `/predict` | `asl_requests_total`, `asl_request_seconds` | `ApiDown`, `HighErrorRate`, `HighLatencyP95` |
| Modèle | modèle chargé, version servie | `asl_model_loaded`, `asl_model_info` | `ModelNotLoaded` |
| Entrées | luminosité des images (PSI + KS vs. jeu de test) | `asl_drift_psi{feature="brightness"}` | `DataDriftDetected` |
| Prédictions | distribution de la confiance maximale, confiance moyenne, taux « aucune détection » | `asl_drift_psi{feature="top_confidence"}`, `asl_prod_mean_confidence`, `asl_prod_no_detection_rate` | `DataDriftDetected`, `LowMeanConfidence` |
| Réentraînement | recommandation | `asl_retrain_recommended` | `RetrainRecommended` |
| Surveillance | exporteur actif | `asl_drift_last_check_timestamp` | `DriftExporterStale` |

## Logs structurés

* **Application** (stdout, JSON) : une ligne par requête (`request_id`, route, statut, durée) ; les erreurs 500 incluent la stack trace.
* **Journal de prédictions** (`logs/predictions.jsonl`, rotatif) : `ts, request_id, model_version, n_detections, top_label, top_confidence, inference_ms, brightness, width, height`. **Jamais l'image** (ENF-07). Désactivable : `PREDICTION_LOG_ENABLED=0`.

## Détection de drift

Référence : distribution mesurée sur le jeu de **test** à l'étape `evaluate` (`reports/monitoring/reference.json`).
Production : les `monitoring.window_size` (1000) dernières prédictions.

* **PSI** (bornes = déciles de la référence) : < 0,1 stable, 0,1–0,2 modéré, > 0,2 net.
* **KS à deux échantillons** : p-value < 0,01.
* Une variable est en **drift** si PSI > 0,2 **et** p < 0,01 (limite les faux positifs).
* Alertes supplémentaires : confiance moyenne < 0,5 ; hausse du taux « aucune détection » > 20 points.
* En dessous de `min_samples` (100) le statut est `insufficient_data` : aucune conclusion, aucune alerte.

Rapport HTML/JSON : `python -m src.monitoring.drift` → `reports/monitoring/drift_report.html` (code de sortie 2 avec `--fail-on-drift`).
L'exporteur (`python -m src.monitoring.exporter`, service `drift-exporter`) recalcule toutes les 60 s et publie les gauges.

Seuils : section `monitoring:` de `params.yaml`.

## Alertes

`configs/prometheus/alert_rules.yml` (validé par `promtool`) → Alertmanager (`configs/alertmanager/alertmanager.yml`, receiver à compléter avec un webhook Slack / e-mail).
Le workflow `continuous-training.yml` accepte un événement `repository_dispatch` de type `drift-alert` ; le lien automatique Alertmanager → GitHub (webhook appelant l'API GitHub avec un jeton) n'est **pas** fourni : en attendant, le CT tourne chaque semaine (cron) ou à la demande, et le flow ne réentraîne que si le drift l'exige.

## Dashboard Grafana

Provisionné automatiquement (`configs/grafana/`) : état API / modèle / drift, débit, 5xx, latences p50/p95 (requête et inférence seule), confiance moyenne, taux sans détection, PSI par variable, prédictions par lettre.

## Performance du modèle

Les métriques officielles viennent de `reports/metrics.json` (jeu de test) et de MLflow ; les remplir ici après l'entraînement réel :

| Modèle | mAP@0.5 | mAP@0.5:0.95 | Précision | Rappel | Latence ONNX p95 (CPU) |
|---|---|---|---|---|---|
| E1 – YOLOv8n | _à compléter_ | _à compléter_ | | | _à compléter_ |
| E2 – YOLOv8s | _à compléter_ | _à compléter_ | | | _à compléter_ |

> Les tests automatisés utilisent un jeu et un modèle **synthétiques** : ils valident le fonctionnement du pipeline, pas la qualité de détection.

## Procédure d'incident

1. `ApiDown` / `ModelNotLoaded` : `docker compose logs backend`, vérifier `models/best.onnx`, sinon rollback (`DEPLOYMENT.md` §6).
2. `DataDriftDetected` : ouvrir `drift_report.html` (quelle variable ? luminosité = nouvel éclairage / caméra ; confiance = nouveaux gestes ou fonds).
3. Si la dégradation est confirmée : collecter et annoter de nouvelles images → `ingest` → `continuous` (`--force`) → vérifier le gate → promotion.
