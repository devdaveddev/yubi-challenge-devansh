# Reproducible build: pinned base image + hash-locked dependencies (requirements.lock).
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src OMP_NUM_THREADS=4
WORKDIR /app

COPY requirements.lock .
RUN pip install --require-hashes -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

# Default: generate sample data, fit, backtest, compare, write output/ (report.html, metrics.json, ...)
CMD ["python", "-m", "yubival", "run", "--data", "data/sample", "--out", "output"]
