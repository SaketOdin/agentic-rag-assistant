"""Ingestion: read a file, chunk, embed, index.

Any supported file type works (see ``ara.parsers``). Markdown may carry front matter::

    ---
    title: Payments on-call runbook
    acl: engineering
    ---

``acl`` is a comma-separated list of groups allowed to read the document; it is copied onto
every chunk so the index can filter at query time. A new document without ``acl`` is readable by
``everyone``; a new version without ``acl`` keeps the readers the document already has.

Sending a document again adds a version, and only if something changed: the hash covers the text,
title, readers and the settings that shape the chunks and vectors.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ara.domain import EVERYONE, Chunk, Document, DocumentInfo, IngestResult, TextSection
from ara.observability import INGESTED_CHUNKS, INGESTED_DOCUMENTS
from ara.parsers import PARSERS, file_suffix, parse
from ara.ports import Embedder, VectorIndex

_HEADING = re.compile(r"^#{1,6}\s+", re.M)
_FRONT_MATTER = re.compile(r"\A\s*---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)
_MARKDOWN = {".md", ".markdown"}


class EmptyDocumentError(ValueError):
    pass


def parse_markdown(doc_id: str, raw: str, source: str = "") -> Document:
    title, body = doc_id.replace("-", " ").title(), raw
    acl: list[str] | None = None
    if match := _FRONT_MATTER.match(raw):
        body = raw[match.end():]
        for line in match[1].splitlines():
            key, _, value = line.partition(":")
            key, value = key.strip().lower(), value.strip()
            if key == "title" and value:
                title = value
            elif key == "acl":
                acl = [g.strip() for g in value.split(",") if g.strip()]
                if not acl:  # "acl:" with nothing after it is a mistake, not "everyone"
                    raise ValueError(f"{source or doc_id}: 'acl' is empty; name at least one group")
    return Document(id=doc_id, title=title, text=body.strip(), source=source, acl_groups=acl)


def document_id(filename: str) -> str:
    """A readable id from a filename: ``handbook.md`` -> ``handbook``, ``Q3 plan.pdf`` -> ``Q3-plan.pdf``."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    base = name.rsplit(".", 1)[0] if file_suffix(name) in _MARKDOWN else name
    slug = re.sub(r"[^A-Za-z0-9._\-]+", "-", base).strip("-.")[:180]
    if not base.isascii():  # letters were lost, so two names could end up the same
        slug = f"{slug}-{hashlib.sha256(name.encode()).hexdigest()[:8]}".strip("-")
    return slug or "document"


def read_document(filename: str, data: bytes, doc_id: str | None = None) -> tuple[Document, str | None]:
    """Parse a file into a document. Returns it with a warning about anything left out.
    CPU-bound: call it in a thread. Raises ``ValueError`` for files that can't be read."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    doc_id = doc_id or document_id(name)
    parsed = parse(name, data)
    if file_suffix(name) in _MARKDOWN:
        return parse_markdown(doc_id, parsed.sections[0].text, name), parsed.warning
    sections = [TextSection(text=s.text, location=s.location) for s in parsed.sections if s.text.strip()]
    title = name.rsplit(".", 1)[0].strip() or name
    text = "\n\n".join(s.text for s in sections)
    return Document(id=doc_id, title=title, text=text, source=name, sections=sections), parsed.warning


def load_directory(path: str | Path) -> list[Document]:
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a folder")
    files = [p for p in sorted(root.iterdir()) if p.is_file() and file_suffix(p.name) in PARSERS]
    docs = []
    for p in files:
        try:
            docs.append(read_document(p.name, p.read_bytes())[0])
        except ValueError as exc:
            raise ValueError(f"{p.name}: {exc}") from exc
    return docs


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
        if overlap_words >= size_words:
            raise ValueError("the chunk overlap must be smaller than the chunk size")
        self._index = index
        self._embedder = embedder
        self._size, self._overlap = size_words, overlap_words

    async def ingest(self, docs: list[Document]) -> list[IngestResult]:
        return [await self.ingest_one(doc) for doc in docs]

    async def ingest_one(self, doc: Document) -> IngestResult:
        current = await self._index.get_document(doc.id)
        # Never widen who can read a document just because an update didn't mention it.
        groups = doc.acl_groups or (current.acl_groups if current else [EVERYONE])
        groups = sorted(set(groups))
        digest = self._digest(doc, groups)
        if current and current.content_hash == digest:
            INGESTED_DOCUMENTS.labels(status="unchanged").inc()
            return IngestResult(document=current, status="unchanged")

        pieces = [
            (text, section.location)
            for section in (doc.sections or [TextSection(text=doc.text)])
            for text in chunk_text(section.text, self._size, self._overlap)
        ]
        if not pieces:
            raise EmptyDocumentError(f"{doc.source or doc.id}: no text found")
        vectors = await self._embedder.embed_documents([f"{doc.title}\n{t}" for t, _ in pieces])
        chunks = [
            Chunk(id=f"{doc.id}#{i}", doc_id=doc.id, title=doc.title, source=doc.source,
                  location=location, ordinal=i, text=t, acl_groups=groups, embedding=v)
            for i, ((t, location), v) in enumerate(zip(pieces, vectors, strict=True))
        ]
        info = DocumentInfo(
            id=doc.id, title=doc.title, source=doc.source, acl_groups=groups, content_hash=digest,
            version=current.version + 1 if current else 1, chunks=len(chunks),
        )
        await self._index.save_document(info, chunks)
        INGESTED_CHUNKS.inc(len(chunks))
        status = "updated" if current else "created"
        INGESTED_DOCUMENTS.labels(status=status).inc()
        return IngestResult(document=info, status=status)  # type: ignore[arg-type]

    def _digest(self, doc: Document, groups: list[str]) -> str:
        parts = [doc.title, doc.source, doc.text, [[s.text, s.location] for s in doc.sections], groups,
                 self._embedder.name, self._size, self._overlap]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()
