"""Evidence store and context assembly.

Every tool result is normalised into ``Evidence`` with provenance and a stable ID, merged
into a per-run store (same ID or same normalised text => one item, provenance unioned), then
ranked for the answer prompt:

1. Reciprocal Rank Fusion across *all* retrieval calls that returned the item, so a passage
   found by several queries (or by both the original and a re-query) rises.
2. Per-document cap, so one long document can't crowd out other sources.
3. Source diversity: every source type that produced evidence keeps at least one slot.
"""

from __future__ import annotations

import hashlib
import re

from ara.domain import Evidence, NumberedEvidence

_WS = re.compile(r"\s+")


def text_fingerprint(text: str) -> str:
    norm = _WS.sub(" ", text.lower()).strip()
    return hashlib.sha1(norm.encode()).hexdigest()[:16]


def short_hash(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:10]


class EvidenceStore:
    def __init__(self) -> None:
        self._items: dict[str, Evidence] = {}
        self._by_fingerprint: dict[str, str] = {}

    def add(self, ev: Evidence, call_id: str) -> str:
        """Insert or merge; returns the canonical evidence ID."""
        fp = text_fingerprint(ev.text)
        canonical = ev.id if ev.id in self._items else self._by_fingerprint.get(fp, ev.id)
        existing = self._items.get(canonical)
        if existing is None:
            ev = ev.model_copy(update={"retrieved_by": [call_id], "ranks": [ev.rank]})
            self._items[ev.id] = ev
            self._by_fingerprint[fp] = ev.id
            return ev.id
        if call_id not in existing.retrieved_by:
            existing.retrieved_by.append(call_id)
            existing.ranks.append(ev.rank)
        existing.score = max(existing.score, ev.score)
        return canonical

    def get(self, evidence_id: str) -> Evidence | None:
        return self._items.get(evidence_id)

    def all(self) -> list[Evidence]:
        return list(self._items.values())

    def __len__(self) -> int:
        return len(self._items)


def assemble_context(
    store: EvidenceStore, max_items: int, max_per_doc: int, rrf_k: int = 60
) -> list[NumberedEvidence]:
    items = store.all()
    for ev in items:
        ev.fused_score = sum(1.0 / (rrf_k + r) for r in ev.ranks) + 1e-6 * ev.score
    ranked = sorted(items, key=lambda e: (e.fused_score, e.score), reverse=True)

    chosen: list[Evidence] = []
    per_doc: dict[str, int] = {}
    for ev in ranked:
        if len(chosen) >= max_items:
            break
        if ev.doc_id:
            if per_doc.get(ev.doc_id, 0) >= max_per_doc:
                continue
            per_doc[ev.doc_id] = per_doc.get(ev.doc_id, 0) + 1
        chosen.append(ev)

    # Guarantee one slot per source type that produced anything (provenance diversity).
    for stype in ("doc", "web", "api"):
        if any(e.source_type == stype for e in chosen):
            continue
        candidate = next((e for e in ranked if e.source_type == stype), None)
        if candidate is None:
            continue
        if len(chosen) >= max_items:
            # Drop the lowest-ranked item whose source type stays represented without it.
            for i in range(len(chosen) - 1, -1, -1):
                st = chosen[i].source_type
                if sum(1 for e in chosen if e.source_type == st) > 1:
                    chosen.pop(i)
                    break
            else:
                continue
        chosen.append(candidate)

    chosen.sort(key=lambda e: (e.fused_score, e.score), reverse=True)
    return [NumberedEvidence(n=i, evidence=e) for i, e in enumerate(chosen, start=1)]
