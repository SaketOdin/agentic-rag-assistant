"""PostgreSQL + pgvector adapter for the ``VectorIndex`` port.

* Dense: HNSW index, cosine distance.
* Sparse: generated ``tsvector`` column + GIN index, ranked with ``ts_rank_cd``.
* ACL: ``acl_groups text[]`` with a GIN index; every query filters with the array-overlap
  operator ``acl_groups && $groups`` *inside* the SQL, so rows the caller may not read never
  leave the database.
"""

from __future__ import annotations

from pathlib import Path

import asyncpg

from ara.adapters.memory_index import rrf_fuse
from ara.domain import Chunk

MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"


def _vec(embedding: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in embedding) + "]"


def _row_to_chunk(r: asyncpg.Record) -> Chunk:
    return Chunk(
        id=r["id"],
        doc_id=r["doc_id"],
        title=r["title"],
        source=r["source"],
        ordinal=r["ordinal"],
        text=r["text"],
        acl_groups=list(r["acl_groups"]),
    )


class PgVectorIndex:
    def __init__(self, dsn: str, dim: int, rrf_k: int = 60, candidates: int = 30) -> None:
        self._dsn, self._dim = dsn, dim
        self._rrf_k, self._candidates = rrf_k, candidates
        self._pool: asyncpg.Pool | None = None

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("PgVectorIndex.start() was not called")
        return self._pool

    async def start(self) -> None:
        self._pool = await asyncpg.create_pool(self._dsn, min_size=1, max_size=10)
        async with self.pool.acquire() as conn:
            for path in sorted(MIGRATIONS.glob("*.sql")):
                await conn.execute(path.read_text().replace("{{DIM}}", str(self._dim)))

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()

    async def ping(self) -> bool:
        try:
            return await self.pool.fetchval("SELECT 1") == 1
        except Exception:
            return False

    async def count(self) -> int:
        return int(await self.pool.fetchval("SELECT count(*) FROM ara_chunks"))

    async def replace_document(self, doc_id: str, chunks: list[Chunk]) -> None:
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute("DELETE FROM ara_chunks WHERE doc_id = $1", doc_id)
            await conn.executemany(
                """
                INSERT INTO ara_chunks (id, doc_id, title, source, ordinal, text, acl_groups, embedding)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8::vector)
                """,
                [
                    (c.id, c.doc_id, c.title, c.source, c.ordinal, c.text, c.acl_groups,
                     _vec(c.embedding or []))
                    for c in chunks
                ],
            )

    async def search(
        self, query: str, embedding: list[float], groups: frozenset[str], k: int
    ) -> list[tuple[Chunk, float]]:
        grp = sorted(groups)
        dense = await self.pool.fetch(
            """
            SELECT * FROM ara_chunks WHERE acl_groups && $1::text[]
            ORDER BY embedding <=> $2::vector LIMIT $3
            """,
            grp, _vec(embedding), self._candidates,
        )
        sparse = await self.pool.fetch(
            """
            SELECT c.*, ts_rank_cd(c.tsv, q) AS rank
            FROM ara_chunks c, websearch_to_tsquery('english', $2) q
            WHERE c.acl_groups && $1::text[] AND c.tsv @@ q
            ORDER BY rank DESC LIMIT $3
            """,
            grp, query, self._candidates,
        )
        chunks = {r["id"]: _row_to_chunk(r) for r in [*dense, *sparse]}
        fused = rrf_fuse([[r["id"] for r in sparse], [r["id"] for r in dense]], self._rrf_k)
        best = sorted(fused, key=lambda c: fused[c], reverse=True)[:k]
        if not best:
            return []
        top = fused[best[0]]
        return [(chunks[cid], fused[cid] / top) for cid in best]
