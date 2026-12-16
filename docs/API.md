# Documentation de l'API

Documentation interactive (OpenAPI / Swagger) : **http://localhost:8000/docs** (ReDoc : `/redoc`).
Spécification exportée : [`docs/openapi.json`](openapi.json) (régénérer : voir bas de page).

| Méthode | Route | Description |
|---|---|---|
| GET | `/health` | Statut du serveur, modèle chargé, version, device |
| GET | `/model/metadata` | Version, architecture, classes, mAP (depuis `models/model_info.json`) |
| POST | `/predict` | Image (`multipart/form-data`, champ `file`) → détections JSON |
| POST | `/predict/visualize` | Même chose, renvoie l'image JPEG annotée |
| GET | `/metrics` | Métriques Prometheus (hors schéma OpenAPI) |

Paramètres de requête de `/predict` : `conf` (0–1, défaut 0,25), `iou` (0–1, défaut 0,45).

## Exemple

```bash
curl -F "file=@main.jpg" "http://localhost:8000/predict?conf=0.3"
```

```json
{
  "detections": [{"label": "A", "confidence": 0.93, "bbox": {"x1": 120.5, "y1": 80.0, "x2": 310.2, "y2": 295.7}}],
  "inference_time_ms": 12.3,
  "model_version": "yolov8n-asl-e1_yolov8n-3fa2c1d"
}
```

## Codes d'erreur

| Code | Cause |
|---|---|
| 400 | Type de fichier non image, fichier vide, image illisible |
| 422 | Paramètre hors bornes (`conf`, `iou`) |
| 503 | Modèle non chargé (fichier ONNX absent) |
| 500 | Erreur interne (journalisée avec stack trace et `X-Request-ID`) |

Chaque réponse porte un en-tête `X-Request-ID` retrouvable dans les logs JSON.

## Régénérer `openapi.json`

```bash
cd backend && MODEL_PATH=none python -c "import json; from app.main import app; json.dump(app.openapi(), open('../docs/openapi.json','w'), indent=2)"
```
