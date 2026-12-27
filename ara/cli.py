"""Command line interface.

    ara ingest data/sample                      # index a folder (PDF, Word, Excel, Markdown, ...)
    ara documents                               # list what is indexed
    ara delete travel-expense-policy            # remove a document
    ara ask "What is the hotel cap?" --groups employees --docs data/sample
    ara ask "..." --trace                       # print the full run trace as JSON
    ara serve                                   # run the HTTP API

With the default in-memory index, ``ask`` needs ``--docs`` to load documents in the same
process; with ``ARA_VECTOR_BACKEND=postgres`` the index persists between commands.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from ara.config import get_settings
from ara.container import ROOT, build_container
from ara.domain import Principal
from ara.ingest import load_directory


async def _ingest(path: str) -> int:
    c = build_container(get_settings())
    await c.start()
    try:
        results = await c.ingestion.ingest(load_directory(path))
    finally:
        await c.close()
    for r in results:
        print(f"{r.document.id}: {r.status}, version {r.document.version}, {r.document.chunks} chunks")
    return 0


async def _documents(delete: str | None) -> int:
    settings = get_settings()
    if settings.vector_backend == "memory":
        print("The in-memory index is empty between commands; set ARA_VECTOR_BACKEND=postgres.",
              file=sys.stderr)
        return 1
    c = build_container(settings)
    await c.start()
    try:
        if delete:
            found = await c.index.delete_document(delete)
            print(f"{delete}: {'deleted' if found else 'not found'}")
            return 0 if found else 1
        for d in await c.index.list_documents(None):
            print(f"{d.id}  v{d.version}  {d.chunks} chunks  readers: {', '.join(d.acl_groups)}  {d.title}")
    finally:
        await c.close()
    return 0


async def _ask(args: argparse.Namespace) -> int:
    c = build_container(get_settings())
    await c.start()
    try:
        if args.docs:
            await c.ingestion.ingest(load_directory(args.docs))
        principal = Principal(user_id=args.user, groups=frozenset(args.groups.split(",")))
        if args.stream:
            run_id = ""
            async for ev in c.agent.stream(args.question, principal):
                run_id = ev["run_id"]
                if ev["type"] not in ("answer", "done"):
                    print(f"[{ev['type']}] {json.dumps(ev['data'], default=str)[:300]}", file=sys.stderr)
            stored = await c.runs.get(run_id)
            assert stored is not None
            trace = stored
        else:
            trace = await c.agent.run(args.question, principal)
    finally:
        await c.close()
    if args.trace:
        print(trace.model_dump_json(indent=2))
        return 0
    final = trace.final
    assert final is not None
    print(final.text)
    if final.citations:
        print("\nSources:")
        for cit in final.citations:
            where = cit.url or ", ".join(w for w in (cit.chunk_id, cit.location) if w)
            print(f"  [{cit.n}] {cit.title}" + (f" - {where}" if where else " (internal API)"))
    print(f"\n(run {trace.run_id} | outcome={final.outcome} | steps={trace.steps_used} | "
          f"requeries={trace.requery_rounds} | cost=${trace.usage.cost_usd:.4f})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ara", description="Agentic RAG knowledge assistant")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="index a folder of documents")
    p_ingest.add_argument("path", nargs="?", default=str(ROOT / "data" / "sample"))

    sub.add_parser("documents", help="list indexed documents (Postgres index)")
    p_delete = sub.add_parser("delete", help="remove a document (Postgres index)")
    p_delete.add_argument("doc_id")

    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--user", default="cli-user")
    p_ask.add_argument("--groups", default="employees", help="comma-separated ACL groups")
    p_ask.add_argument("--docs", help="folder to ingest first (needed with the in-memory index)")
    p_ask.add_argument("--trace", action="store_true", help="print the run trace as JSON")
    p_ask.add_argument("--stream", action="store_true", help="print steps to stderr as they happen")

    p_serve = sub.add_parser("serve", help="run the HTTP API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.cmd == "ingest":
        return asyncio.run(_ingest(args.path))
    if args.cmd in ("documents", "delete"):
        return asyncio.run(_documents(getattr(args, "doc_id", None)))
    if args.cmd == "ask":
        return asyncio.run(_ask(args))
    import uvicorn

    uvicorn.run("ara.main:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
