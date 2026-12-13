#!/usr/bin/env bash
# Azure App Service (Linux) startup command:  bash startup.sh
# --preload trains/loads the models once before workers fork; --timeout covers first-run training.
exec gunicorn --bind=0.0.0.0:${PORT:-8000} --workers=${WEB_CONCURRENCY:-2} --threads=4 \
  --timeout 600 --preload --access-logfile - app:server
