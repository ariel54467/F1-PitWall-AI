# PitWall AI in one container: the API and the website on one port.
#   docker build -t pitwall-ai .
#   docker run -p 8000:8000 pitwall-ai          ->  http://localhost:8000  (API docs at /api/docs)
# Hosting platforms that set $PORT (Render, Fly.io, Railway, Cloud Run) are supported.

# --- 1. Build the website --------------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- 2. Python runtime with the trained models ------------------------------------------
FROM python:3.12-slim
# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app/backend
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ ./
COPY --from=web /web/dist /app/frontend/dist
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
# OpenF1 responses are cached under /app/backend/data/cache. Mount a volume there to keep the
# cache across restarts (the first visit to a session downloads it, later visits are instant).
CMD ["sh", "-c", "uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
