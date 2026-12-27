"""The Postgres index and run store against a real Postgres + pgvector.

CI runs this with a ``pgvector/pgvector`` service container. Locally it is skipped unless a
database is reachable at ``ARA_TEST_DATABASE_URL`` (default: the docker-compose service).
CI sets ``ARA_REQUIRE_PG=1`` so that an unreachable database fails instead of skipping.

Every test gets its own schema, so nothing is written to tables you already have.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator

import asyncpg
import pytest

from ara.adapters import pgvector_index
from ara.adapters.database import MIGRATIONS, Database
from ara.adapters.embeddings import HashingEmbedder
from ara.adapters.pgvector_index import PgVectorIndex
from ara.adapters.run_store import PgRunStore
from ara.domain import EVERYONE, Document, DocumentConflict, Feedback, RunTrace
from ara.ingest import IngestionService, load_directory
from tests.conftest import ALICE, SAMPLES, make_settings, ready_container

DSN = os.getenv("ARA_TEST_DATABASE_URL", "postgresql://ara:ara@localhost:5432/ara")
EMB = HashingEmbedder(384)


@pytest.fixture
async def dsn() -> AsyncIterator[str]:
    try:
        conn = await asyncpg.connect(DSN, timeout=5)
    except Exception as exc:  # connection refused, auth failure...
        if os.getenv("ARA_REQUIRE_PG") == "1":  # CI: a missing database is a failure, not a skip
            raise
        pytest.skip(f"Postgres/pgvector not available: {type(exc).__name__}")
    schema = f"ara_test_{uuid.uuid4().hex[:10]}"
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await conn.execute(f"CREATE SCHEMA {schema}")
    try:
        yield f"{DSN}{'&' if '?' in DSN else '?'}search_path={schema},public"
    finally:
        await conn.execute(f"DROP SCHEMA {schema} CASCADE")
        await conn.close()


@pytest.fixture
async def db(dsn: str) -> AsyncIterator[Database]:
    database = Database(dsn, 384)
    await database.start()
    yield database
    await database.close()


async def test_hybrid_search_with_acl(db: Database) -> None:
    index = PgVectorIndex(db)
    await IngestionService(index, EMB, 120, 20).ingest(load_directory(SAMPLES))
    q = "PAY-5021 card processor timeout"
    hits = await index.search(q, await EMB.embed_query(q), frozenset({"engineering"}), 3)
    assert hits and hits[0][0].doc_id == "payments-oncall-runbook"

    q = "Project Falcon approved budget"
    employee = await index.search(q, await EMB.embed_query(q), frozenset({"employees", EVERYONE}), 10)
    execs = await index.search(q, await EMB.embed_query(q), frozenset({"exec"}), 10)
    assert employee and not any(c.doc_id == "project-falcon" for c, _ in employee)
    assert execs and all(c.doc_id == "project-falcon" for c, _ in execs)


async def test_nothing_is_lost_when_the_vector_index_misses_it(
    dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The approximate index filters late, so it can return nothing for someone who may read few
    documents. Whether it does depends on chance, so the miss is simulated here."""
    # These settings make Postgres use the vector index wherever a query allows it.
    db = Database(f"{dsn}&enable_seqscan=off&enable_bitmapscan=off&enable_sort=off", 384)
    await db.start()
    index = PgVectorIndex(db)
    await IngestionService(index, EMB, 120, 20).ingest(
        [Document(id="a", title="Zebra", text="stripes", acl_groups=["few"]),
         Document(id="b", title="Lunch", text="menu", acl_groups=["staff"])])
    vector = await EMB.embed_query("something else")
    args = (["few"], pgvector_index._vec(vector), 5)
    plans = ["\n".join(r[0] for r in await db.pool.fetch(f"EXPLAIN {sql}", *args))
             for sql in (pgvector_index._DENSE, pgvector_index._DENSE_EXACT)]
    assert "hnsw" in plans[0] and "hnsw" not in plans[1]

    monkeypatch.setattr(pgvector_index, "_DENSE", pgvector_index._DENSE.replace("WHERE", "WHERE false AND"))
    hits = await index.search("something else", vector, frozenset({"few"}), 5)
    await db.close()
    assert [c.doc_id for c, _ in hits] == ["a"]


async def test_versions_list_and_delete(db: Database) -> None:
    index = PgVectorIndex(db)
    svc = IngestionService(index, EMB, 120, 20)
    doc = Document(id="d", title="D", text="one", acl_groups=["exec"])
    assert [(await svc.ingest_one(doc)).status for _ in range(2)] == ["created", "unchanged"]
    second = await svc.ingest_one(Document(id="d", title="D", text="two"))
    assert (second.status, second.document.version, second.document.acl_groups) == ("updated", 2, ["exec"])
    assert await index.list_documents(frozenset({EVERYONE})) == []
    assert [d.id for d in await index.list_documents(None)] == ["d"]
    assert await index.delete_document("d") and not await index.delete_document("d")
    assert await index.count() == 0


async def test_simultaneous_uploads_leave_one_consistent_version(db: Database) -> None:
    index = PgVectorIndex(db)
    svc = IngestionService(index, EMB, 120, 20)
    results = await asyncio.gather(
        *(svc.ingest_one(Document(id="d", title="D", text=f"text {i}")) for i in range(6)),
        return_exceptions=True)
    assert all(not isinstance(r, BaseException) or isinstance(r, DocumentConflict) for r in results)
    stored = await index.get_document("d")
    assert stored and stored.version == sum(not isinstance(r, BaseException) for r in results)
    assert await index.count() == 1


async def test_upgrade_from_the_first_release(dsn: str) -> None:
    conn = await asyncpg.connect(dsn)
    await conn.execute((MIGRATIONS / "001_init.sql").read_text().replace("{{DIM}}", "384"))
    vector = "[" + ",".join(["0.1"] * 384) + "]"
    for i in range(2):
        await conn.execute("INSERT INTO ara_chunks (id, doc_id, title, ordinal, text, acl_groups, embedding) "
                           "VALUES ($1, 'old', 'Old', $2, 'text', '{exec}', $3::vector)",
                           f"old#{i}", i, vector)
    await conn.close()
    database = Database(dsn, 384)
    await asyncio.gather(database.start(), Database(dsn, 384).start())  # two replicas start together
    index = PgVectorIndex(database)
    old = await index.get_document("old")
    assert old and (old.version, old.chunks, old.acl_groups) == (1, 2, ["exec"])
    svc = IngestionService(index, EMB, 120, 20)
    updated = await svc.ingest_one(Document(id="old", title="Old", text="new"))
    assert (updated.document.version, updated.document.acl_groups) == (2, ["exec"])
    await database.close()


async def test_runs_and_feedback_survive_a_restart(dsn: str, db: Database) -> None:
    trace = RunTrace(run_id="r1", user_id="alice", groups=[], question="a\x00b \\u0000", model="m",
                     status="done")
    store = PgRunStore(db)
    await store.save(trace)
    await store.set_feedback("r1", Feedback(helpful=True))
    await store.save(trace)  # a late save keeps the feedback
    again = Database(dsn, 384)
    await again.start()
    found = await PgRunStore(again).get("r1")
    assert found and found.question == "ab \\u0000" and found.feedback == Feedback(helpful=True)

    await db.pool.execute("UPDATE ara_runs SET created_at = now() - interval '91 days'")
    await store.save(trace.model_copy(update={"run_id": "r2"}))
    assert await store.get("r1") is None and await store.get("r2") is not None
    await again.close()


async def test_agent_end_to_end(dsn: str) -> None:
    c = await ready_container(make_settings(vector_backend="postgres", database_url=dsn))
    trace = await c.agent.run("What is the hotel cap per night?", ALICE)
    assert trace.final and "250" in trace.final.text
    stored = await c.runs.get(trace.run_id)
    assert stored and stored.events[-1].type == "done"
    await c.close()
