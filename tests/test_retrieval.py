from __future__ import annotations

import pytest

from ara.adapters.embeddings import HashingEmbedder, cosine
from ara.adapters.memory_index import MemoryIndex, rrf_fuse
from ara.domain import EVERYONE, Chunk, Document
from ara.ingest import IngestionService, chunk_text, load_directory, parse_markdown
from ara.text import content_terms, key_terms, sentences
from tests.conftest import SAMPLES


def test_content_terms_drop_stopwords_and_stem() -> None:
    assert content_terms("What are the hotel caps for employees?") == {"hotel", "cap", "employee"}


def test_key_terms_pick_identifiers_and_proper_nouns() -> None:
    keys = key_terms("What is the status of ticket INC-1042 for Priya Raman?")
    assert {"inc-1042", "priya", "raman"} <= keys
    assert "status" not in keys


def test_sentences_split() -> None:
    assert sentences("One fact. Two facts! Three?") == ["One fact.", "Two facts!", "Three?"]


def test_rrf_rewards_agreement() -> None:
    scores = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert scores["a"] == scores["b"] > scores["c"] > 0
    assert set(scores) == {"a", "b", "c", "d"}


async def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    e = HashingEmbedder(64)
    v1, v2 = await e.embed_query("hotel cap"), await e.embed_query("hotel cap")
    assert v1 == v2
    assert abs(cosine(v1, v1) - 1.0) < 1e-9


def test_front_matter_sets_title_and_acl() -> None:
    doc = parse_markdown("x", "---\ntitle: Secret plan\nacl: exec, board\n---\n# Body\nHello.")
    assert doc.title == "Secret plan"
    assert doc.acl_groups == ["exec", "board"]
    assert parse_markdown("y", "no front matter").acl_groups is None  # not stated
    assert parse_markdown("z", "---\nA rule, not front matter").text.startswith("---")
    with pytest.raises(ValueError, match="acl"):
        parse_markdown("w", "---\nacl:\n---\nHello.")


def test_chunker_keeps_headings_and_overlaps() -> None:
    text = "# Leave\n\n" + " ".join(f"w{i}" for i in range(250))
    chunks = chunk_text(text, size_words=100, overlap_words=10)
    assert len(chunks) == 3
    assert all(c.startswith("Leave: ") for c in chunks)
    assert chunks[1].split()[1] == "w90"  # 10-word overlap with the previous window


async def _index() -> MemoryIndex:
    idx = MemoryIndex()
    await IngestionService(idx, HashingEmbedder(384), 120, 20).ingest(load_directory(SAMPLES))
    return idx


async def test_hybrid_search_finds_exact_codes() -> None:
    idx = await _index()
    emb = await HashingEmbedder(384).embed_query("PAY-5021")
    hits = await idx.search("PAY-5021", emb, frozenset({"engineering"}), 3)
    assert hits[0][0].doc_id == "payments-oncall-runbook"
    assert hits[0][1] == 1.0  # scores normalised to the best hit


async def test_acl_filtering_hides_documents_from_other_groups() -> None:
    idx = await _index()
    emb = await HashingEmbedder(384).embed_query("Project Falcon budget")
    employee_hits = await idx.search("Project Falcon budget", emb, frozenset({"employees", EVERYONE}), 10)
    exec_hits = await idx.search("Project Falcon budget", emb, frozenset({"exec"}), 10)
    assert all(c.doc_id != "project-falcon" for c, _ in employee_hits)
    assert exec_hits and all(c.doc_id == "project-falcon" for c, _ in exec_hits)


async def test_no_visible_chunks_returns_empty() -> None:
    idx = await _index()
    assert await idx.search("leave", [0.0] * 384, frozenset({"nobody"}), 5) == []


async def test_replace_document_removes_old_chunks() -> None:
    idx = MemoryIndex()
    svc = IngestionService(idx, HashingEmbedder(64), 50, 5)
    doc = Document(id="d", title="D", text="alpha beta. " * 100)
    await svc.ingest([doc])
    before = await idx.count()
    await svc.ingest([Document(id="d", title="D", text="short")])
    assert before > 1 and await idx.count() == 1


def test_chunk_ids_are_citation_anchors() -> None:
    c = Chunk(id="doc#3", doc_id="doc", title="t", source="s", ordinal=3, text="x", acl_groups=["a"])
    assert c.id == f"{c.doc_id}#{c.ordinal}"
