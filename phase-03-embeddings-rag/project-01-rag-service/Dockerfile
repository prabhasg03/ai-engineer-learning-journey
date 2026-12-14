# syntax=docker/dockerfile:1.7

FROM node:20-alpine AS frontend

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build -- --outDir /out --emptyOutDir


FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --prefix=/install .


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN groupadd --system sourceline \
    && useradd --system --gid sourceline --create-home sourceline

WORKDIR /app
COPY --from=builder /install /usr/local
COPY src ./src
COPY db ./db
COPY corpus ./corpus
COPY --from=frontend /out ./static

USER sourceline
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=2)"

CMD ["uvicorn", "sourceline.main:app", "--host", "0.0.0.0", "--port", "8000"]
