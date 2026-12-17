# Builds the frontend, then a Python image that serves API + UI and runs workers/scheduler.
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
ARG INSTALL_MODELS=0
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
WORKDIR /app/backend
COPY backend/requirements.txt backend/requirements-models.txt ./
RUN pip install --no-cache-dir -r requirements.txt && \
    if [ "$INSTALL_MODELS" = "1" ]; then pip install --no-cache-dir -r requirements-models.txt; fi
COPY backend/ ./
COPY --from=web /web/dist /app/frontend/dist
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
