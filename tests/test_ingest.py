from __future__ import annotations

from pathlib import Path

import pytest

from ara.adapters.embeddings import HashingEmbedder
from ara.adapters.memory_index import MemoryIndex
from ara.domain import EVERYONE, Document, DocumentConflict
from ara.ingest import (
    EmptyDocumentError,
    IngestionService,
    document_id,
    load_directory,
    read_document,
)
from tests import files


def test_reads_real_files_and_remembers_where_text_was() -> None:
    doc, warning = read_document("Q3 plan.pdf", files.pdf("Revenue grew", "", "Costs fell"))
    assert (doc.id, doc.title, doc.source) == ("Q3-plan.pdf", "Q3 plan", "Q3 plan.pdf")
    assert [s.text for s in doc.sections] == ["Revenue grew", "Costs fell"]
    assert [s.location for s in doc.sections] == ["page 1", "page 3"]
    assert warning and "1 of 3 pages (2)" in warning

    word, _ = read_document("rates.docx", files.docx("Rates", "Per day.", [["City", "Cap"], ["Oslo", "300"]]))
    assert word.sections[0].location == 'section "Rates"' and "City: Oslo; Cap: 300." in word.text
    sheet, _ = read_document("prices.xlsx", files.xlsx("Prices", [["Item", "Price"], ["Pen", 3]]))
    assert sheet.sections[0].location == 'sheet "Prices"' and "Item: Pen; Price: 3." in sheet.text
    deck, _ = read_document("talk.pptx", files.pptx("Hello", "Goodbye"))
    assert [s.location for s in deck.sections] == ["slide 1", "slide 2"]
    page, _ = read_document("a.html", b"<h1>Rules</h1><script>x()</script><p>Be <b>kind</b></p>")
    assert "Be kind" in page.text and "x()" not in page.text


@pytest.mark.parametrize(("name", "data"), [("a.exe", b"MZ"), ("noending", b"x"), ("a.pdf", b"not a pdf"),
                                            ("a.docx", b"PK broken")])
def test_unreadable_files_are_value_errors(name: str, data: bytes) -> None:
    with pytest.raises(ValueError):
        read_document(name, data)


def test_document_ids_are_readable_and_do_not_collide() -> None:
    assert document_id("employee-handbook.md") == "employee-handbook"
    assert document_id(r"C:\files\Plan 2.pdf") == "Plan-2.pdf"
    assert document_id("報告.pdf") != document_id("計画.pdf")
    assert document_id("policy.pdf") != document_id("policy.docx")


def test_load_directory_takes_every_supported_file(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("Alpha", encoding="utf-8")
    (tmp_path / "b.pdf").write_bytes(files.pdf("Beta"))
    (tmp_path / "c.zip").write_bytes(b"ignored")
    assert [d.id for d in load_directory(tmp_path)] == ["a", "b.pdf"]
    with pytest.raises(NotADirectoryError):
        load_directory(tmp_path / "missing")


def _service() -> tuple[MemoryIndex, IngestionService]:
    index = MemoryIndex()
    return index, IngestionService(index, HashingEmbedder(64), 50, 5)


async def test_versions_and_unchanged_documents() -> None:
    index, svc = _service()
    doc = Document(id="d", title="D", text="first text")
    assert (await svc.ingest_one(doc)).status == "created"
    assert (await svc.ingest_one(doc)).status == "unchanged"
    changed = await svc.ingest_one(doc.model_copy(update={"text": "second text"}))
    assert (changed.status, changed.document.version) == ("updated", 2)
    hits = await index.search("first second", [0.0] * 64, frozenset({EVERYONE}), 5)
    assert [c.text for c, _ in hits] == ["second text"]


async def test_an_update_never_widens_the_readers_by_accident() -> None:
    index, svc = _service()
    await svc.ingest_one(Document(id="d", title="D", text="secret", acl_groups=["exec"]))
    updated = await svc.ingest_one(Document(id="d", title="D", text="secret, revised"))
    assert updated.document.acl_groups == ["exec"]
    assert await index.search("secret", [0.0] * 64, frozenset({EVERYONE}), 5) == []
    opened = await svc.ingest_one(Document(id="d", title="D", text="secret, revised", acl_groups=[EVERYONE]))
    assert opened.status == "updated"  # readers alone are a change
    assert await index.search("secret", [0.0] * 64, frozenset({EVERYONE}), 5)


async def test_empty_document_keeps_the_old_version() -> None:
    index, svc = _service()
    await svc.ingest_one(Document(id="d", title="D", text="something"))
    with pytest.raises(EmptyDocumentError):
        await svc.ingest_one(Document(id="d", title="D", text="  \n "))
    assert await index.count() == 1


async def test_two_updates_at_once_cannot_both_win() -> None:
    index, svc = _service()
    first = (await svc.ingest_one(Document(id="d", title="D", text="one"))).document
    second = first.model_copy(update={"version": 2})
    await index.save_document(second, [])
    with pytest.raises(DocumentConflict):
        await index.save_document(second, [])
