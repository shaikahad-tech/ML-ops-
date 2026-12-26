# syntax=docker/dockerfile:1
# General API image. Use Dockerfile.serving for an image with a baked model.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_PYTHON=3.12 \
    PATH="/app/.venv/bin:$PATH" \
    MLOPS_DISABLE_DOCS=true \
    MLOPS_RATE_LIMIT_PER_MINUTE=60

WORKDIR /app

# Install the build tool from a hash-pinned requirements file. The project
# lockfile is then used in frozen mode so dependency resolution cannot drift.
COPY requirements-build.txt ./
RUN python -m pip install --no-cache-dir --require-hashes -r requirements-build.txt

COPY pyproject.toml uv.lock README.md LICENSE run.py ./
COPY mlops ./mlops
RUN uv sync --frozen --no-dev

COPY configs ./configs

RUN useradd --system --uid 10001 --user-group app \
    && chown -R app:app /app

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

# Set MLFLOW_TRACKING_URI/MLOPS_MODEL_ALIAS or mount a verified model at
# /app/model. Production deployments must also set MLOPS_ENV=production and an
# API key through a secret.
CMD ["python", "-m", "uvicorn", "mlops.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
