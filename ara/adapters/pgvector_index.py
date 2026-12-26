"""PostgreSQL + pgvector adapter for the ``VectorIndex`` port.

* Dense: HNSW index, cosine distance.
* Sparse: generated ``tsvector`` column + GIN index, ranked with ``ts_rank_cd``.
* ACL: ``acl_groups text[]`` with a GIN index; every query filters with the array-overlap
  operator ``acl_groups && $groups`` *inside* the SQL, so rows the caller may not read never
  leave the database.
"""

from __future__ import annotations

import asyncpg

from ara.adapters.database import Database
from ara.adapters.memory_index import rrf_fuse
from ara.domain import Chunk, DocumentConflict, DocumentInfo
from ara.text import STOPWORDS, tokens

_DENSE = """
SELECT * FROM ara_chunks WHERE acl_groups && $1::text[]
ORDER BY embedding <=> $2::vector LIMIT $3
"""
# "+ 0" keeps the planner from using the approximate index.
_DENSE_EXACT = _DENSE.replace("embedding <=> $2::vector", "(embedding <=> $2::vector) + 0")


def _vec(embedding: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in embedding) + "]"


def _keywords(query: str) -> str:
    """Match any of the words. Requiring all of them, as a plain query does, finds nothing for
    most questions written as a sentence; ranking still puts passages with more of them first."""
    words = dict.fromkeys(t for t in tokens(query) if t not in STOPWORDS)
    return " OR ".join(f'"{w}"' for w in words)


def _row_to_chunk(r: asyncpg.Record) -> Chunk:
    return Chunk(
        id=r["id"],
        doc_id=r["doc_id"],
        title=r["title"],
        source=r["source"],
        location=r["location"],
        ordinal=r["ordinal"],
        text=r["text"],
        acl_groups=list(r["acl_groups"]),
    )


class PgVectorIndex:
    def __init__(self, db: Database, rrf_k: int = 60, candidates: int = 30) -> None:
        self._db = db
        self._rrf_k, self._candidates = rrf_k, candidates

    async def start(self) -> None:
        await self._db.start()

    async def close(self) -> None:
        await self._db.close()

    async def ping(self) -> bool:
        return await self._db.ping()

    async def count(self) -> int:
        return int(await self._db.pool.fetchval("SELECT count(*) FROM ara_chunks"))

    async def get_document(self, doc_id: str) -> DocumentInfo | None:
        row = await self._db.pool.fetchrow("SELECT * FROM ara_documents WHERE id = $1", doc_id)
        return DocumentInfo(**dict(row)) if row else None

    async def list_documents(self, groups: frozenset[str] | None) -> list[DocumentInfo]:
        rows = await self._db.pool.fetch(
            "SELECT * FROM ara_documents WHERE $1::text[] IS NULL OR acl_groups && $1::text[] ORDER BY id",
            None if groups is None else sorted(groups),
        )
        return [DocumentInfo(**dict(r)) for r in rows]

    async def save_document(self, info: DocumentInfo, chunks: list[Chunk]) -> None:
        async with self._db.pool.acquire() as conn, conn.transaction():
            values = (info.id, info.title, info.source, info.acl_groups, info.content_hash,
                      info.version, info.chunks, info.updated_at)
            if info.version == 1:
                saved = await conn.fetchval(
                    """
                    INSERT INTO ara_documents
                        (id, title, source, acl_groups, content_hash, version, chunks, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8) ON CONFLICT (id) DO NOTHING RETURNING id
                    """,
                    *values,
                )
            else:
                saved = await conn.fetchval(
                    """
                    UPDATE ara_documents SET title = $2, source = $3, acl_groups = $4,
                        content_hash = $5, version = $6, chunks = $7, updated_at = $8
                    WHERE id = $1 AND version = $6 - 1 RETURNING id
                    """,
                    *values,
                )
            if saved is None:
                raise DocumentConflict(info.id)
            await conn.execute("DELETE FROM ara_chunks WHERE doc_id = $1", info.id)
            await conn.executemany(
                """
                INSERT INTO ara_chunks
                    (id, doc_id, title, source, location, ordinal, text, acl_groups, embedding)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::vector)
                """,
                [
                    (c.id, c.doc_id, c.title, c.source, c.location, c.ordinal, c.text, c.acl_groups,
                     _vec(c.embedding or []))
                    for c in chunks
                ],
            )

    async def delete_document(self, doc_id: str) -> bool:
        async with self._db.pool.acquire() as conn, conn.transaction():
            found = await conn.fetchval("DELETE FROM ara_documents WHERE id = $1 RETURNING id", doc_id)
            await conn.execute("DELETE FROM ara_chunks WHERE doc_id = $1", doc_id)
        return found is not None

    async def search(
        self, query: str, embedding: list[float], groups: frozenset[str], k: int
    ) -> list[tuple[Chunk, float]]:
        grp = sorted(groups)
        dense = await self._db.pool.fetch(_DENSE, grp, _vec(embedding), self._candidates)
        if len(dense) < self._candidates:
            # The vector index is approximate and filters late, so it can miss the few documents
            # someone may read. Few readable rows are also quick to compare one by one.
            dense = await self._db.pool.fetch(_DENSE_EXACT, grp, _vec(embedding), self._candidates)
        sparse = await self._db.pool.fetch(
            """
            SELECT c.*, ts_rank_cd(c.tsv, q) AS rank
            FROM ara_chunks c, websearch_to_tsquery('english', $2) q
            WHERE c.acl_groups && $1::text[] AND c.tsv @@ q
            ORDER BY rank DESC, c.id LIMIT $3
            """,
            grp, _keywords(query), self._candidates,
        )
        chunks = {r["id"]: _row_to_chunk(r) for r in [*dense, *sparse]}
        fused = rrf_fuse([[r["id"] for r in sparse], [r["id"] for r in dense]], self._rrf_k)
        best = sorted(fused, key=lambda c: fused[c], reverse=True)[:k]
        if not best:
            return []
        top = fused[best[0]]
        return [(chunks[cid], fused[cid] / top) for cid in best]
