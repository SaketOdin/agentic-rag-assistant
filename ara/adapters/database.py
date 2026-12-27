"""The Postgres connection pool, shared by the index and the run store, and the schema setup."""

from __future__ import annotations

from pathlib import Path

import asyncpg

MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"
_MIGRATION_LOCK = 4_172_001  # any fixed number: replicas starting together take turns


class Database:
    def __init__(self, dsn: str, dim: int) -> None:
        self._dsn, self._dim = dsn, dim
        self._pool: asyncpg.Pool | None = None

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("Database.start() was not called")
        return self._pool

    async def start(self) -> None:
        if self._pool is not None:
            return
        # Without iterative scans the vector index looks at a fixed number of neighbours and
        # filters afterwards, so someone who can read few documents could get no results.
        pool = await asyncpg.create_pool(
            self._dsn, min_size=1, max_size=10, server_settings={"hnsw.iterative_scan": "strict_order"}
        )
        try:
            async with pool.acquire() as conn, conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock($1)", _MIGRATION_LOCK)
                for path in sorted(MIGRATIONS.glob("*.sql")):
                    sql = path.read_text(encoding="utf-8")
                    await conn.execute(sql.replace("{{DIM}}", str(self._dim)))
        except BaseException:
            await pool.close()
            raise
        self._pool = pool

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def ping(self) -> bool:
        try:
            return bool(await self.pool.fetchval("SELECT 1") == 1)
        except Exception:
            return False
