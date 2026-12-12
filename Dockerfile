# syntax=docker/dockerfile:1
# Production image for Recalibra. One image runs either service:
#   RECALIBRA_SERVICE=api  (default) -> FastAPI on port 8000
#   RECALIBRA_SERVICE=ui             -> Streamlit dashboard on port 8501

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

# Native libraries needed by some wheels at runtime (libgomp for XGBoost/LightGBM).
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 recalibra \
 && useradd --uid 10001 --gid recalibra --create-home --shell /usr/sbin/nologin recalibra

WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt ./
RUN pip install --upgrade pip \
 && pip install -r requirements.txt

# Application code (changes often, so it comes last).
COPY app ./app
COPY ui ./ui
COPY scripts ./scripts
COPY configs ./configs
COPY docker/entrypoint.sh ./docker/entrypoint.sh
COPY pyproject.toml ./

# Writable folders for models, datasets, plots and the MLflow store.
RUN mkdir -p /app/artifacts /app/mlruns \
 && chmod +x /app/docker/entrypoint.sh \
 && chown -R recalibra:recalibra /app/artifacts /app/mlruns

ENV RECALIBRA_SERVICE=api \
    PORT=8000 \
    LOG_FORMAT=json \
    APP_ENV=production \
    ARTIFACTS_DIR=/app/artifacts \
    MLFLOW_TRACKING_URI=sqlite:////app/mlruns/mlflow.db

USER recalibra

EXPOSE 8000 8501

# Health check adapts to the service it runs (API: /healthz, UI: Streamlit health route).
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD sh -c 'if [ "$RECALIBRA_SERVICE" = "ui" ]; then curl -fsS http://127.0.0.1:${PORT:-8501}/_stcore/health; else curl -fsS http://127.0.0.1:${PORT:-8000}/healthz; fi' || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]
