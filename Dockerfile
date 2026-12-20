# syntax=docker/dockerfile:1.7
# ---- build stage: build wheels once, keep the runtime image small ----
FROM python:3.12-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml README.md ./
COPY ara ./ara
RUN pip wheel --wheel-dir /wheels ".[embeddings,otel]"

# ---- runtime stage ----
FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/srv/.cache FASTEMBED_CACHE_PATH=/srv/.cache/fastembed
RUN useradd --create-home --uid 10001 app
WORKDIR /srv
COPY --from=builder /wheels /wheels
RUN pip install /wheels/* && rm -rf /wheels
COPY ara ./ara
COPY data ./data
COPY migrations ./migrations
RUN mkdir -p /srv/.cache && chown -R app:app /srv/.cache
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/healthz').status==200 else 1)"
CMD ["uvicorn", "ara.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
