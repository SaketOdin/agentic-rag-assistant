"""Ingestion: parse markdown with front matter (title + ACL), chunk, embed, index.

Front matter example::

    ---
    title: Payments on-call runbook
    acl: engineering
    ---

``acl`` is a comma-separated list of groups allowed to read the document; it is copied onto
every chunk so the index can filter at query time. Missing ``acl`` means ``everyone``.
"""

from __future__ import annotations

import re
from pathlib import Path

from ara.domain import EVERYONE, Chunk, Document
from ara.observability import INGESTED_CHUNKS
from ara.ports import Embedder, VectorIndex

_HEADING = re.compile(r"^#{1,6}\s+", re.M)


def parse_markdown(doc_id: str, raw: str, source: str = "") -> Document:
    title, acl, body = doc_id.replace("-", " ").title(), [EVERYONE], raw
    if raw.startswith("---"):
        _, front, body = raw.split("---", 2)
        for line in front.strip().splitlines():
            key, _, value = line.partition(":")
            key, value = key.strip().lower(), value.strip()
            if key == "title" and value:
                title = value
            elif key == "acl" and value:
                acl = [g.strip() for g in value.split(",") if g.strip()]
    return Document(id=doc_id, title=title, text=body.strip(), source=source, acl_groups=acl)


def load_directory(path: str | Path) -> list[Document]:
    root = Path(path)
    return [
        parse_markdown(p.stem, p.read_text(encoding="utf-8"), source=p.name)
        for p in sorted(root.glob("*.md"))
    ]


def chunk_text(text: str, size_words: int, overlap_words: int) -> list[str]:
    """Structure-aware chunking: split on headings, then pack paragraphs into windows of
    ~``size_words`` with ``overlap_words`` carried over. Each section keeps its heading so a
    chunk is understandable (and citable) on its own."""
    sections = [s.strip() for s in re.split(r"(?=^#{1,6}\s)", text, flags=re.M) if s.strip()]
    chunks: list[str] = []
    for section in sections:
        lines = section.splitlines()
        heading = _HEADING.sub("", lines[0]).strip() if _HEADING.match(lines[0]) else ""
        body = "\n".join(lines[1:] if heading else lines).strip()
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        window: list[str] = []
        for para in paras:
            words = para.split()
            if window and len(window) + len(words) > size_words:
                chunks.append(_join(heading, window))
                window = window[-overlap_words:] if overlap_words else []
            window.extend(words)
            while len(window) > size_words:
                chunks.append(_join(heading, window[:size_words]))
                window = window[size_words - overlap_words:]
        if window:
            chunks.append(_join(heading, window))
    return chunks


def _join(heading: str, words: list[str]) -> str:
    text = " ".join(words)
    return f"{heading}: {text}" if heading else text


class IngestionService:
    def __init__(self, index: VectorIndex, embedder: Embedder, size_words: int, overlap_words: int) -> None:
        self._index = index
        self._embedder = embedder
        self._size, self._overlap = size_words, overlap_words

    async def ingest(self, docs: list[Document]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for doc in docs:
            texts = chunk_text(doc.text, self._size, self._overlap)
            vectors = await self._embedder.embed_documents(
                [f"{doc.title}\n{t}" for t in texts]
            )
            chunks = [
                Chunk(id=f"{doc.id}#{i}", doc_id=doc.id, title=doc.title, source=doc.source,
                      ordinal=i, text=t, acl_groups=doc.acl_groups, embedding=v)
                for i, (t, v) in enumerate(zip(texts, vectors, strict=True))
            ]
            await self._index.replace_document(doc.id, chunks)
            INGESTED_CHUNKS.inc(len(chunks))
            counts[doc.id] = len(chunks)
        return counts
