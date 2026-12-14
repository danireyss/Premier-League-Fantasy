FROM python:3.11-slim

# uv handles dependency resolution and the venv; ships as a static binary.
# Keep this in step with the uv that writes uv.lock locally.
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/

WORKDIR /app

# Install dependencies from the lockfile first so that layer is cached
# separately from source changes. --locked fails the build if uv.lock is out
# of date with pyproject.toml instead of silently resolving something new.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
RUN uv sync --locked --no-dev

COPY app.py ./
# The pages and shared UI code; app.py is only the st.navigation entry point.
COPY ui ./ui

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

EXPOSE 8501

# Run the venv's entry points directly rather than through `uv run`, which
# re-syncs at startup and needs network access to rebuild the project.
# Overridden per-service in docker-compose.yml (ingest vs. streamlit).
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
