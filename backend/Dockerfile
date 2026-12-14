FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock backend/README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY backend/src src
RUN uv sync --locked --no-dev

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app \
    && mkdir -p /app/data && chown app /app/data
WORKDIR /app/backend
COPY --from=build /app/backend /app/backend
COPY backend/alembic.ini ./
COPY backend/migrations migrations
COPY artifacts /app/artifacts
ENV PATH=/app/backend/.venv/bin:$PATH PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
CMD ["uvicorn", "fraud_cba.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
