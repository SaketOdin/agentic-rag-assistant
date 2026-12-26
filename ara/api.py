"""HTTP API.

* ``POST /v1/documents`` - ingest documents as text, with ACL groups (requires the ingest group).
* ``POST /v1/documents/upload`` - the same for one file: PDF, Word, Excel, PowerPoint, HTML, CSV, text.
* ``GET /v1/documents``, ``DELETE /v1/documents/{id}`` - list and remove documents.
* ``POST /v1/ask``       - run the agent. ``stream=true`` returns Server-Sent Events: one event
  per step (plan, model_turn, tool_result, sufficiency, requery, draft, verification), then
  ``answer`` and ``done``.
* ``GET  /v1/runs/{id}`` - the full run trace (owner only).
* ``POST /v1/runs/{id}/feedback`` - was the answer helpful? (owner only)
* ``GET  /`` - a small page to ask questions and manage documents.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, field_validator

from ara.container import Container
from ara.domain import (
    Document,
    DocumentConflict,
    DocumentInfo,
    Feedback,
    FinalAnswer,
    IngestResult,
    Principal,
    RunTrace,
)
from ara.ingest import EmptyDocumentError, read_document
from ara.observability import FEEDBACK, HTTP_LATENCY, HTTP_REQUESTS
from ara.parsers import UnsupportedFileType

STATIC = Path(__file__).parent / "static"
DOC_ID = r"^[A-Za-z0-9._\-]+$"
PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
                               "connect-src 'self'; base-uri 'none'; form-action 'none'; "
                               "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class DocumentIn(BaseModel):
    id: str = Field(min_length=1, max_length=200, pattern=DOC_ID)
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=2_000_000)
    source: str = ""
    # Left out: a new document is for everyone, an existing one keeps its readers.
    acl_groups: list[str] | None = Field(default=None, min_length=1)

    @field_validator("title", "text", "source")
    @classmethod
    def _no_nul(cls, value: str) -> str:
        return value.replace("\x00", "")  # Postgres can't store it


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=500)


class IngestResponse(BaseModel):
    chunks: dict[str, int]
    documents: list[IngestResult]


class UploadResponse(IngestResult):
    warning: str | None = None  # e.g. pages without readable text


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


def get_manager(c: ContainerDep, principal: PrincipalDep) -> Principal:
    if c.settings.ingest_group not in principal.groups:
        raise HTTPException(status_code=403, detail=f"requires group {c.settings.ingest_group!r}")
    return principal


ManagerDep = Annotated[Principal, Depends(get_manager)]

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
async def ingest(body: IngestRequest, c: ContainerDep, _: ManagerDep) -> IngestResponse:
    results = await c.ingestion.ingest([Document(**d.model_dump()) for d in body.documents])
    return IngestResponse(chunks={r.document.id: r.document.chunks for r in results}, documents=results)


@router.post("/v1/documents/upload", response_model=UploadResponse, status_code=201)
async def upload(
    c: ContainerDep,
    _: ManagerDep,
    file: Annotated[UploadFile, File()],
    doc_id: Annotated[str | None, Form(max_length=200, pattern=DOC_ID)] = None,
    title: Annotated[str | None, Form(max_length=300)] = None,
    acl_groups: Annotated[str | None, Form(description="Comma-separated groups")] = None,
) -> UploadResponse:
    """The same filename adds a new version of the same document; ``doc_id`` picks one yourself."""
    limit = c.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"the file is larger than {c.settings.max_upload_mb} MB")
    try:
        doc, warning = await asyncio.to_thread(read_document, file.filename or "", data, doc_id)
    except UnsupportedFileType as exc:
        raise HTTPException(415, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if title and title.strip():
        doc.title = title.strip()
    if acl_groups is not None:
        doc.acl_groups = [g.strip() for g in acl_groups.split(",") if g.strip()] or None
    if doc_id is None:
        current = await c.index.get_document(doc.id)
        if current and current.source != doc.source:
            raise HTTPException(409, f"document {doc.id!r} came from {current.source or 'text'!r}. "
                                     "Send doc_id to replace it or to pick another id.")
    result = await c.ingestion.ingest_one(doc)
    return UploadResponse(**dict(result), warning=warning)


@router.get("/v1/documents", response_model=list[DocumentInfo])
async def list_documents(c: ContainerDep, principal: PrincipalDep) -> list[DocumentInfo]:
    manager = c.settings.ingest_group in principal.groups
    return await c.index.list_documents(None if manager else principal.effective_groups)


@router.delete("/v1/documents/{doc_id}", status_code=204)
async def delete_document(doc_id: str, c: ContainerDep, _: ManagerDep) -> None:
    if not await c.index.delete_document(doc_id):
        raise HTTPException(404, "document not found")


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
    return await _own_run(run_id, c, principal)


@router.post("/v1/runs/{run_id}/feedback", status_code=204)
async def feedback(run_id: str, body: Feedback, c: ContainerDep, principal: PrincipalDep) -> None:
    trace = await _own_run(run_id, c, principal)
    body.comment = body.comment.replace("\x00", "")
    await c.runs.set_feedback(run_id, body)
    if trace.feedback is None:  # count each answer once, even if the reader changes their mind
        FEEDBACK.labels(helpful=str(body.helpful).lower()).inc()


async def _own_run(run_id: str, c: Container, principal: Principal) -> RunTrace:
    trace = await c.runs.get(run_id)
    # Same 404 for "missing" and "not yours": don't leak which run IDs exist.
    if trace is None or trace.user_id != principal.user_id:
        raise HTTPException(status_code=404, detail="run not found")
    return trace


@router.get("/", include_in_schema=False)
async def page() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)


async def _unreadable(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=422)


async def _conflict(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=409)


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
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.add_exception_handler(EmptyDocumentError, _unreadable)
    app.add_exception_handler(DocumentConflict, _conflict)
    app.middleware("http")(metrics_middleware)
