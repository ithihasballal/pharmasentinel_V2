# syntax=docker/dockerfile:1
# PharmaSentinel production image: three stages, one small runtime image.
#
#   build    -> turns the app and its pinned dependencies into wheels
#   train    -> trains the classifier with exactly the library versions it will run with
#   runtime  -> slim image: installed wheels + lexicons + trained model, non-root user
#
# Build:  docker compose build        (or: docker build -t pharmasentinel-api .)

ARG PYTHON_VERSION=3.13

# ---------------------------------------------------------------- build
FROM python:${PYTHON_VERSION}-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY pyproject.toml README.md constraints.txt ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels -c constraints.txt .

# ---------------------------------------------------------------- train
FROM python:${PYTHON_VERSION}-slim AS train
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PVS_HOME=/app
COPY --from=build /wheels /wheels
RUN pip install --no-index --find-links=/wheels pvsentinel
WORKDIR /app
COPY lexicons ./lexicons
COPY scripts/train.py ./scripts/train.py
# Seeded, so every build produces the same model; metrics.json records its scores.
RUN python scripts/train.py --data synthetic

# ---------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PVS_HOME=/app
RUN useradd --create-home --uid 10001 appuser
COPY --from=build /wheels /wheels
RUN pip install --no-index --find-links=/wheels pvsentinel && rm -rf /wheels

WORKDIR /app
COPY lexicons ./lexicons
COPY scripts/serve.py ./scripts/serve.py
COPY --from=train /app/artifacts ./artifacts
RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["python", "scripts/serve.py"]
