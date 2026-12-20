"""PgVectorIndex against a real Postgres + pgvector.

CI runs this with a ``pgvector/pgvector`` service container. Locally it is skipped unless a
database is reachable at ``ARA_TEST_DATABASE_URL`` (default: the docker-compose service).
CI sets ``ARA_REQUIRE_PG=1`` so that an unreachable database fails instead of skipping.
"""

from __future__ import annotations

import os
import uuid

import pytest

from ara.adapters.embeddings import HashingEmbedder
from ara.adapters.pgvector_index import PgVectorIndex
from ara.domain import EVERYONE
from ara.ingest import IngestionService, load_directory
from tests.conftest import SAMPLES

DSN = os.getenv("ARA_TEST_DATABASE_URL", "postgresql://ara:ara@localhost:5432/ara")


@pytest.fixture
async def index() -> PgVectorIndex:
    idx = PgVectorIndex(DSN, dim=384)
    try:
        await idx.start()
    except Exception as exc:  # connection refused, auth failure, no pgvector...
        if os.getenv("ARA_REQUIRE_PG") == "1":  # CI: a missing database is a failure, not a skip
            raise
        pytest.skip(f"Postgres/pgvector not available at {DSN}: {type(exc).__name__}")
    return idx


async def test_pgvector_hybrid_search_with_acl(index: PgVectorIndex) -> None:
    emb = HashingEmbedder(384)
    docs = load_directory(SAMPLES)
    suffix = uuid.uuid4().hex[:6]
    for d in docs:  # unique ids so parallel/previous runs don't collide
        d.id = f"{d.id}-{suffix}"
    try:
        await IngestionService(index, emb, 120, 20).ingest(docs)
        q = "PAY-5021 card processor timeout"
        hits = await index.search(q, await emb.embed_query(q), frozenset({"engineering"}), 3)
        assert hits and hits[0][0].doc_id == f"payments-oncall-runbook-{suffix}"

        q = "Project Falcon approved budget"
        employee = await index.search(q, await emb.embed_query(q), frozenset({"employees", EVERYONE}), 10)
        execs = await index.search(q, await emb.embed_query(q), frozenset({"exec"}), 10)
        assert not any(c.doc_id.startswith("project-falcon") for c, _ in employee)
        assert execs and all(c.doc_id.startswith("project-falcon") for c, _ in execs)
    finally:
        for d in docs:
            await index.replace_document(d.id, [])
        await index.close()
