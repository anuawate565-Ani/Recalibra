#!/bin/sh
# Starts either the API or the dashboard, selected by RECALIBRA_SERVICE.
#   RECALIBRA_SERVICE=api  -> FastAPI on $PORT (default 8000)
#   RECALIBRA_SERVICE=ui   -> Streamlit on $PORT (default 8501)
set -eu

case "${RECALIBRA_SERVICE:-api}" in
  api)
    exec uvicorn app.main:app \
      --host 0.0.0.0 \
      --port "${PORT:-8000}" \
      --proxy-headers \
      --forwarded-allow-ips="*" \
      --workers 1 \
      --log-level "$(echo "${LOG_LEVEL:-info}" | tr '[:upper:]' '[:lower:]')"
    ;;
  ui)
    exec streamlit run ui/app.py \
      --server.address 0.0.0.0 \
      --server.port "${PORT:-8501}" \
      --server.headless true \
      --browser.gatherUsageStats false
    ;;
  *)
    echo "Unknown RECALIBRA_SERVICE='${RECALIBRA_SERVICE}'. Use 'api' or 'ui'." >&2
    exit 2
    ;;
esac
