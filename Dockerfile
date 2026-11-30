FROM node:22-slim@sha256:83f487e0a63425e5b4d146fb5e5be574bcbe1b7b843d3ebafdd95eaf7767a7e5 AS frontend-build
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DEMO_ACCESS_ENABLED=true SESSION_COOKIE_SECURE=true
COPY backend/requirements.txt ./requirements.txt
COPY backend/requirements-demo.txt ./requirements-demo.txt
RUN pip install --no-cache-dir -r requirements.txt -r requirements-demo.txt
COPY backend/app ./app
COPY backend/knowledge ./knowledge
COPY backend/scripts/summarize_demo_traces.py ./scripts/summarize_demo_traces.py
COPY --from=frontend-build /build/frontend/dist ./app/dist
USER 10001:10001
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1}"]
