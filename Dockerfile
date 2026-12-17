# The image Railway deploys from main (railway.json): the API, without dev dependencies.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY eval ./eval
RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# Apply the migrations, then serve on the port the platform gives (8000 when run by hand).
CMD ["sh", "-c", "python -m askmystuff.db migrate && exec uvicorn askmystuff.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
