# One image for every AtlasML process: the API, the MLflow server, and the
# training and monitoring jobs. They differ only in the command they run, so a
# model trained by one container is always loadable by another.
#
# Build from the project root:
#   docker build -f deployment/Dockerfile -t atlasml .

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ATLASML_HOME=/app

# libgomp is the OpenMP runtime LightGBM and XGBoost need.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, read straight from pyproject.toml. This layer is rebuilt
# only when the dependencies change, not on every code edit. The constraints
# file pins the exact versions the project was tested with.
COPY pyproject.toml ./
COPY deployment/constraints.txt deployment/constraints.txt
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['postgres']))" > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt -c deployment/constraints.txt

# Then the project itself, which is quick.
COPY src ./src
RUN pip install --no-deps .

COPY configs ./configs
COPY api ./api
COPY pipelines ./pipelines
COPY scripts ./scripts

# Run as an ordinary user, not root. The folders that Compose mounts volumes on
# are created here, owned by that user, so a new volume inherits the ownership.
RUN useradd --create-home atlasml \
    && mkdir -p /app/artifacts/monitoring /app/artifacts/training /app/data /mlartifacts \
    && chown -R atlasml:atlasml /app /mlartifacts
USER atlasml

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD curl --fail --silent http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
