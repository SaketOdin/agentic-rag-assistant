"""In-memory hybrid index: BM25 (Okapi) + cosine similarity, fused with Reciprocal Rank
Fusion, with document-level ACL filtering applied *before* ranking."""

from __future__ import annotations

import math
from collections import Counter

from ara.adapters.embeddings import cosine
from ara.domain import Chunk, DocumentConflict, DocumentInfo
from ara.text import content_terms, term_list


def rrf_fuse(rankings: list[list[str]], k: int) -> dict[str, float]:
    """Reciprocal Rank Fusion: sum of 1 / (k + rank) across ranked lists."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._tf: dict[str, Counter[str]] = {}
        self._len: dict[str, int] = {}
        self._df: Counter[str] = Counter()

    def add(self, key: str, text: str) -> None:
        self.remove(key)
        tf = Counter(term_list(text))
        self._tf[key], self._len[key] = tf, sum(tf.values())
        self._df.update(tf.keys())

    def remove(self, key: str) -> None:
        tf = self._tf.pop(key, None)
        if tf is not None:
            self._df.subtract(tf.keys())
            self._len.pop(key, None)

    def score(self, query: str, keys: list[str]) -> dict[str, float]:
        n = len(self._tf) or 1
        avg = (sum(self._len.values()) / n) or 1.0
        q = content_terms(query)
        out: dict[str, float] = {}
        for key in keys:
            tf, length, s = self._tf[key], self._len[key], 0.0
            for term in q:
                f = tf.get(term, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / avg))
            if s > 0:
                out[key] = s
        return out


class MemoryIndex:
    def __init__(self, rrf_k: int = 60, candidates: int = 30) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._by_doc: dict[str, list[str]] = {}
        self._docs: dict[str, DocumentInfo] = {}
        self._bm25 = BM25()
        self._rrf_k = rrf_k
        self._candidates = candidates

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def ping(self) -> bool:
        return True

    async def count(self) -> int:
        return len(self._chunks)

    async def get_document(self, doc_id: str) -> DocumentInfo | None:
        return self._docs.get(doc_id)

    async def list_documents(self, groups: frozenset[str] | None) -> list[DocumentInfo]:
        return [d for _, d in sorted(self._docs.items())
                if groups is None or groups.intersection(d.acl_groups)]

    async def save_document(self, info: DocumentInfo, chunks: list[Chunk]) -> None:
        stored = self._docs.get(info.id)
        if info.version != (stored.version + 1 if stored else 1):
            raise DocumentConflict(info.id)
        self._drop_chunks(info.id)
        for c in chunks:
            self._chunks[c.id] = c
            self._bm25.add(c.id, f"{c.title}\n{c.text}")
        self._by_doc[info.id] = [c.id for c in chunks]
        self._docs[info.id] = info

    async def delete_document(self, doc_id: str) -> bool:
        self._drop_chunks(doc_id)
        return self._docs.pop(doc_id, None) is not None

    def _drop_chunks(self, doc_id: str) -> None:
        for cid in self._by_doc.pop(doc_id, []):
            self._chunks.pop(cid, None)
            self._bm25.remove(cid)

    async def search(
        self, query: str, embedding: list[float], groups: frozenset[str], k: int
    ) -> list[tuple[Chunk, float]]:
        # ACL first: a chunk is visible iff it shares at least one group with the caller.
        visible = [cid for cid, c in self._chunks.items() if groups.intersection(c.acl_groups)]
        if not visible:
            return []
        kw = self._bm25.score(query, visible)
        kw_rank = sorted(kw, key=lambda c: kw[c], reverse=True)[: self._candidates]
        dense = {cid: cosine(embedding, self._chunks[cid].embedding or []) for cid in visible}
        dense_rank = [c for c in sorted(dense, key=lambda c: dense[c], reverse=True) if dense[c] > 0]
        fused = rrf_fuse([kw_rank, dense_rank[: self._candidates]], self._rrf_k)
        best = sorted(fused, key=lambda c: fused[c], reverse=True)[:k]
        if not best:
            return []
        top = fused[best[0]]
        return [(self._chunks[cid], fused[cid] / top) for cid in best]
