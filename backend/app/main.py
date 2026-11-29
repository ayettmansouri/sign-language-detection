import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from app import monitoring as mon
from app.inference import CLASSES, InvalidImageError, YOLOInference, load_model_info
from app.schemas import (
    BoundingBox,
    Detection,
    HealthResponse,
    ModelMetadata,
    PredictResponse,
)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "models/best.onnx")
MODEL_INFO_PATH = os.getenv("MODEL_INFO_PATH", "models/model_info.json")
INPUT_SIZE = int(os.getenv("INPUT_SIZE", 416))
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]

logger = mon.setup_logging()

# Global inference engine (loaded once at startup)
engine: YOLOInference = None
model_info: dict = load_model_info(MODEL_INFO_PATH)
# Journal des predictions (JSON Lines, sans image) : alimente la detection de drift
prediction_logger = mon.PredictionLogger()


# ── Lifespan (replaces deprecated @app.on_event) ─────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, model_info
    model_info = load_model_info(MODEL_INFO_PATH)
    try:
        engine = YOLOInference(model_path=MODEL_PATH, input_size=INPUT_SIZE)
        mon.log_event(logger, logging.INFO, "model_loaded", path=MODEL_PATH, version=model_info["model_version"])
    except Exception as exc:  # noqa: BLE001 - l'API reste joignable (503) pour que /health explique le probleme
        engine = None
        mon.log_event(logger, logging.ERROR, "model_load_failed", path=MODEL_PATH, error=str(exc))
    mon.MODEL_LOADED.set(1 if engine is not None else 0)
    mon.MODEL_INFO.labels(version=model_info["model_version"]).set(1)
    yield
    engine = None
    mon.MODEL_LOADED.set(0)
    mon.log_event(logger, logging.INFO, "model_unloaded")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sign Language Detection API",
    description="Real-time ASL alphabet detection using YOLOv8n + ONNX Runtime",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    """Identifiant de requete, log JSON structure et metriques Prometheus pour chaque appel."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception:
        logger.error(
            "unhandled_error",
            exc_info=True,
            extra={"extra_fields": {"request_id": request_id, "path": request.url.path}},
        )
        raise
    finally:
        route = request.scope.get("route")
        endpoint = getattr(route, "path", None) or "unmatched"  # evite une cardinalite explosive
        duration = time.perf_counter() - start
        if endpoint != "/metrics":
            mon.REQUESTS.labels(request.method, endpoint, str(status)).inc()
            mon.REQUEST_SECONDS.labels(endpoint).observe(duration)
        if endpoint not in ("/metrics", "/health"):
            mon.log_event(
                logger,
                logging.INFO if status < 400 else logging.WARNING,
                "request",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status=status,
                duration_ms=round(duration * 1000, 2),
            )


# ── Helpers ───────────────────────────────────────────────────────────────────
COLORS = {
    letter: (
        int((i * 47) % 255),
        int((i * 97) % 255),
        int((i * 157) % 255),
    )
    for i, letter in enumerate(CLASSES)
}


def _check_engine():
    if engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")


def _validate_image(file: UploadFile):
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.content_type}'. Only JPEG, PNG, WEBP accepted.",
        )


async def _run_prediction(request: Request, file: UploadFile, conf: float, iou: float, endpoint: str):
    """Validation, inference (hors boucle d'evenements), journal des predictions et metriques."""
    _check_engine()
    _validate_image(file)

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file received")

    try:
        detections, inference_ms, stats = await run_in_threadpool(engine.predict, image_bytes, conf, iou)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    mon.observe_prediction(detections, inference_ms, stats)
    prediction_logger.record(
        request_id=request.state.request_id,
        endpoint=endpoint,
        model_version=model_info["model_version"],
        detections=detections,
        inference_ms=inference_ms,
        stats=stats,
        conf_threshold=conf,
    )
    return image_bytes, detections, inference_ms


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    """Server status and model availability."""
    return HealthResponse(
        status="ok",
        model_loaded=engine is not None,
        model_version=model_info["model_version"],
        device=getattr(engine, "device", "CPU"),
    )


@app.get("/metrics", include_in_schema=False)
def metrics():
    """Metriques au format Prometheus (scrappees par Prometheus)."""
    body, content_type = mon.render_metrics()
    return Response(content=body, media_type=content_type)


@app.get("/model/metadata", response_model=ModelMetadata)
def model_metadata():
    """Model architecture, classes and validation metrics."""
    _check_engine()
    return ModelMetadata(
        model_version=model_info["model_version"],
        architecture=model_info["architecture"],
        input_size=INPUT_SIZE,
        classes=CLASSES,
        map50=model_info["map50"],
        map50_95=model_info["map50_95"],
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    conf: float = Query(default=0.25, ge=0.0, le=1.0, description="Confidence threshold"),
    iou: float = Query(default=0.45, ge=0.0, le=1.0, description="IoU threshold for NMS"),
):
    """Run detection on an uploaded image. Returns detections as JSON."""
    _, detections_raw, inference_ms = await _run_prediction(request, file, conf, iou, "/predict")

    detections = [
        Detection(
            label=d["label"],
            confidence=d["confidence"],
            bbox=BoundingBox(**d["bbox"]),
        )
        for d in detections_raw
    ]

    return PredictResponse(
        detections=detections,
        inference_time_ms=inference_ms,
        model_version=model_info["model_version"],
    )


@app.post("/predict/visualize")
async def predict_visualize(
    request: Request,
    file: UploadFile = File(...),
    conf: float = Query(default=0.25, ge=0.0, le=1.0),
    iou: float = Query(default=0.45, ge=0.0, le=1.0),
):
    """Run detection and return the annotated image with bounding boxes."""
    image_bytes, detections_raw, _ = await _run_prediction(request, file, conf, iou, "/predict/visualize")

    img = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image: cannot decode")

    for d in detections_raw:
        x1, y1, x2, y2 = (
            int(d["bbox"]["x1"]),
            int(d["bbox"]["y1"]),
            int(d["bbox"]["x2"]),
            int(d["bbox"]["y2"]),
        )
        label = d["label"]
        color = COLORS.get(label, (255, 0, 255))

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Draw label background
        text = f"{label} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)

        # Draw label text
        cv2.putText(img, text, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Encode back to JPEG
    _, buffer = cv2.imencode(".jpg", img)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")
