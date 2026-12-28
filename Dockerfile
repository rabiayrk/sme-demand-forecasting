FROM ghcr.io/astral-sh/uv:0.13.8 AS uv


FROM python:3.12-slim AS api

# LightGBM needs OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv

WORKDIR /opt/forecast
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --frozen --no-dev --no-editable --no-cache

# same user id as the Airflow image, because both use the /workspace volume
RUN install -d -o 50000 -g 0 /workspace
ENV SME_HOME=/workspace
USER 50000
CMD [".venv/bin/uvicorn", "sme_forecast.api:app", "--host", "0.0.0.0", "--port", "8000"]


FROM apache/airflow:3.4.1-python3.12 AS airflow

USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv

WORKDIR /opt/forecast
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN UV_PYTHON_INSTALL_DIR=/opt/python uv sync --frozen --no-dev --no-editable --no-cache
RUN install -d -o 50000 -g 0 /workspace
ENV SME_HOME=/workspace SME_PYTHON=/opt/forecast/.venv/bin/python

USER airflow
WORKDIR /opt/airflow
COPY dags dags
