# syntax=docker/dockerfile:1
FROM python:3.12-slim AS backend

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    PORT=8000

WORKDIR /app

# Install system build/runtime deps for psycopg2 and scientific packages cleanly
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install backend + intelligence + pinned LangGraph/Groq dependencies (no Gemini)
COPY requirements.txt ./
COPY intelligence/requirements-intelligence.txt ./intelligence/requirements-intelligence.txt

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install -r intelligence/requirements-intelligence.txt && \
    pip install langgraph==1.3.4 langchain==1.7.0 langchain-groq==1.2.1 langgraph-checkpoint-sqlite==3.2.0

COPY alembic.ini ./
COPY backend ./backend
COPY agents ./agents
COPY intelligence ./intelligence
COPY datasets ./datasets
COPY contracts ./contracts

# Reproduce Member 2 trusted local XGBoost model bundles at image build time
RUN python -m intelligence.reproduce_artifacts

RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health').read()"

CMD ["sh", "-c", "alembic upgrade head && python -m backend.database.seed && uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

