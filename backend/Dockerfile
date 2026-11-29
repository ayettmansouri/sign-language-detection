# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies into a separate folder
COPY requirements.txt .
RUN pip install --prefix=/install --no-cache-dir -r requirements.txt


# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Runtime system dependencies for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY app/ ./app/

# Model is mounted at runtime via docker-compose volume
# ENV variable points to it
ENV MODEL_PATH=models/best.onnx
ENV INPUT_SIZE=416

# Journal des predictions (sans images) : dossier inscriptible par l'utilisateur non-root.
# Monte comme volume nomme dans docker-compose (herite des droits definis ici).
ENV PREDICTION_LOG_PATH=/app/logs/predictions.jsonl
ENV MODEL_INFO_PATH=models/model_info.json

# Non-root user for security
RUN useradd -m appuser && mkdir -p /app/logs && chown appuser:appuser /app/logs
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]