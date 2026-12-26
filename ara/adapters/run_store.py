"""Run-trace storage behind the ``RunStore`` port.

``MemoryRunStore`` is bounded (oldest evicted first) and lost on restart. ``PgRunStore`` keeps
traces across restarts and replicas, and deletes them after a retention period because they
contain people's questions.
"""

from __future__ import annotations

import re
from collections import OrderedDict

from ara.adapters.database import Database
from ara.domain import Feedback, RunTrace

# An escaped NUL, but not an escaped backslash followed by "u0000".
_NUL = re.compile(r"(?<!\\)((?:\\\\)*)\\u0000")


class MemoryRunStore:
    def __init__(self, max_runs: int = 1000) -> None:
        self._runs: OrderedDict[str, RunTrace] = OrderedDict()
        self._feedback: dict[str, Feedback] = {}
        self._max = max_runs

    async def save(self, trace: RunTrace) -> None:
        self._runs[trace.run_id] = trace.model_copy(deep=True)
        self._runs.move_to_end(trace.run_id)
        while len(self._runs) > self._max:
            old, _ = self._runs.popitem(last=False)
            self._feedback.pop(old, None)

    async def get(self, run_id: str) -> RunTrace | None:
        t = self._runs.get(run_id)
        return t.model_copy(deep=True, update={"feedback": self._feedback.get(run_id)}) if t else None

    async def set_feedback(self, run_id: str, feedback: Feedback) -> None:
        if run_id in self._runs:
            self._feedback[run_id] = feedback


class PgRunStore:
    def __init__(self, db: Database, retention_days: int = 90) -> None:
        self._db, self._days = db, retention_days

    async def save(self, trace: RunTrace) -> None:
        # NUL can't be stored in JSONB; a question or a web page may contain one.
        payload = _NUL.sub(r"\1", trace.model_dump_json(exclude={"feedback"}))
        await self._db.pool.execute(
            """
            INSERT INTO ara_runs (run_id, user_id, trace) VALUES ($1, $2, $3::jsonb)
            ON CONFLICT (run_id) DO UPDATE SET trace = EXCLUDED.trace
            """,
            trace.run_id, trace.user_id, payload,
        )
        if trace.status == "done":
            await self._db.pool.execute(
                "DELETE FROM ara_runs WHERE created_at < now() - make_interval(days => $1)", self._days
            )

    async def get(self, run_id: str) -> RunTrace | None:
        row = await self._db.pool.fetchrow(
            "SELECT trace, feedback FROM ara_runs WHERE run_id = $1", run_id
        )
        if row is None:
            return None
        trace = RunTrace.model_validate_json(row["trace"])
        trace.feedback = Feedback.model_validate_json(row["feedback"]) if row["feedback"] else None
        return trace

    async def set_feedback(self, run_id: str, feedback: Feedback) -> None:
        # Its own column: a late save of the trace must not wipe it.
        await self._db.pool.execute(
            "UPDATE ara_runs SET feedback = $2::jsonb WHERE run_id = $1", run_id, feedback.model_dump_json()
        )
