"""ASGI entry point: ``uvicorn ara.main:app``."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ara import api
from ara.config import Settings, get_settings
from ara.container import Container, build_container
from ara.observability import configure_logging, configure_tracing


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or (container.settings if container else get_settings())
    configure_logging(settings.env)
    container = container or build_container(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await container.start()
        try:
            yield
        finally:
            await container.close()

    app = FastAPI(title="Agentic RAG Assistant", version="0.2.0", lifespan=lifespan)
    app.state.container = container
    app.state.principals = settings.principals()
    api.install(app)
    if settings.otel_enabled:
        configure_tracing(app, settings.service_name, settings.otel_endpoint)
    return app


def __getattr__(name: str) -> FastAPI:
    # Lazy module attribute so importing ara.main in tests doesn't build the default app.
    if name == "app":
        return create_app()
    raise AttributeError(name)
