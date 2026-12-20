"""HTTP API.

* ``POST /v1/documents`` - ingest documents with ACL groups (requires the ingest group).
* ``POST /v1/ask``       - run the agent. ``stream=true`` returns Server-Sent Events: one event
  per step (plan, model_turn, tool_result, sufficiency, requery, draft, verification), then
  ``answer`` and ``done``.
* ``GET  /v1/runs/{id}`` - the full run trace (owner only).
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from ara.container import Container
from ara.domain import EVERYONE, Document, FinalAnswer, Principal, RunTrace
from ara.observability import HTTP_LATENCY, HTTP_REQUESTS


class DocumentIn(BaseModel):
    id: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9._\-]+$")
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=2_000_000)
    source: str = ""
    acl_groups: list[str] = Field(default_factory=lambda: [EVERYONE], min_length=1)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=500)


class IngestResponse(BaseModel):
    chunks: dict[str, int]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    stream: bool = False


class AskResponse(BaseModel):
    run_id: str
    answer: FinalAnswer
    steps: int
    requery_rounds: int
    cost_usd: float


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


def get_principal(
    request: Request, x_api_key: Annotated[str | None, Header()] = None
) -> Principal:
    principals: dict[str, Principal] = request.app.state.principals
    if not x_api_key or x_api_key not in principals:
        raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")
    return principals[x_api_key]


ContainerDep = Annotated[Container, Depends(get_container)]
PrincipalDep = Annotated[Principal, Depends(get_principal)]

router = APIRouter()


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(c: ContainerDep, response: Response) -> dict[str, Any]:
    ready = await c.index.ping()
    if not ready:
        response.status_code = 503
    return {"ready": ready}


@router.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.post("/v1/documents", response_model=IngestResponse, status_code=201)
async def ingest(body: IngestRequest, c: ContainerDep, principal: PrincipalDep) -> IngestResponse:
    if c.settings.ingest_group not in principal.groups:
        raise HTTPException(status_code=403, detail=f"requires group {c.settings.ingest_group!r}")
    docs = [Document(**d.model_dump()) for d in body.documents]
    return IngestResponse(chunks=await c.ingestion.ingest(docs))


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n"


@router.post("/v1/ask", response_model=None)
async def ask(body: AskRequest, c: ContainerDep, principal: PrincipalDep) -> AskResponse | StreamingResponse:
    if body.stream:
        async def events() -> AsyncIterator[str]:
            async for ev in c.agent.stream(body.question, principal):
                yield _sse(ev)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    trace = await c.agent.run(body.question, principal)
    assert trace.final is not None
    return AskResponse(run_id=trace.run_id, answer=trace.final, steps=trace.steps_used,
                       requery_rounds=trace.requery_rounds, cost_usd=trace.usage.cost_usd)


@router.get("/v1/runs/{run_id}", response_model=RunTrace)
async def get_run(run_id: str, c: ContainerDep, principal: PrincipalDep) -> RunTrace:
    trace = await c.runs.get(run_id)
    # Same 404 for "missing" and "not yours": don't leak which run IDs exist.
    if trace is None or trace.user_id != principal.user_id:
        raise HTTPException(status_code=404, detail="run not found")
    return trace


async def metrics_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    start = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    path = getattr(route, "path", "unmatched")
    HTTP_REQUESTS.labels(route=path, method=request.method, status=response.status_code).inc()
    HTTP_LATENCY.labels(route=path).observe(time.perf_counter() - start)
    return response


def install(app: FastAPI) -> None:
    app.include_router(router)
    app.middleware("http")(metrics_middleware)
