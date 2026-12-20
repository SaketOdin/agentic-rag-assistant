"""Run-trace storage. In-memory, bounded (oldest evicted first).

A production deployment would persist traces (Postgres JSONB or an object store) so that
``GET /v1/runs/{id}`` works across replicas; the ``RunStore`` port keeps that a new adapter.
"""

from __future__ import annotations

from collections import OrderedDict

from ara.domain import RunTrace


class MemoryRunStore:
    def __init__(self, max_runs: int = 1000) -> None:
        self._runs: OrderedDict[str, RunTrace] = OrderedDict()
        self._max = max_runs

    async def save(self, trace: RunTrace) -> None:
        self._runs[trace.run_id] = trace.model_copy(deep=True)
        self._runs.move_to_end(trace.run_id)
        while len(self._runs) > self._max:
            self._runs.popitem(last=False)

    async def get(self, run_id: str) -> RunTrace | None:
        t = self._runs.get(run_id)
        return t.model_copy(deep=True) if t else None
