from __future__ import annotations

from ara.agent.evidence import EvidenceStore, assemble_context
from ara.agent.verification import NOT_FOUND_TEXT, finalize, merge_verdicts, precheck
from ara.domain import Claim, ClaimVerdict, DraftAnswer, Evidence, NumberedEvidence


def ev(eid: str, text: str, rank: int = 1, doc: str | None = None, stype: str = "doc") -> Evidence:
    return Evidence(id=eid, source_type=stype, title=eid, text=text, score=1.0 / rank, rank=rank,  # type: ignore[arg-type]
                    doc_id=doc, chunk_id=f"{doc}#0" if doc else None,
                    url="https://x.example/a" if stype == "web" else None,
                    api_function="lookup_employee" if stype == "api" else None)


def test_store_merges_same_id_and_same_text() -> None:
    s = EvidenceStore()
    a = s.add(ev("doc:a#0", "Hotel cap is 250 USD.", rank=3, doc="a"), "c1")
    b = s.add(ev("doc:a#0", "Hotel cap is 250 USD.", rank=1, doc="a"), "c2")
    c = s.add(ev("web:zzz", "hotel   cap is 250 usd.", stype="web"), "c3")  # same text, other source
    assert a == b == c == "doc:a#0"
    merged = s.get("doc:a#0")
    assert merged is not None and merged.retrieved_by == ["c1", "c2", "c3"] and len(s) == 1


def test_assembly_ranks_by_cross_query_agreement() -> None:
    s = EvidenceStore()
    s.add(ev("doc:a#0", "A", rank=1, doc="a"), "q1")
    s.add(ev("doc:b#0", "B", rank=2, doc="b"), "q1")
    s.add(ev("doc:b#0", "B", rank=2, doc="b"), "q2")  # found twice -> outranks A
    ctx = assemble_context(s, max_items=10, max_per_doc=3)
    assert [ne.evidence.id for ne in ctx] == ["doc:b#0", "doc:a#0"]
    assert [ne.n for ne in ctx] == [1, 2]


def test_assembly_caps_per_doc_and_keeps_source_diversity() -> None:
    s = EvidenceStore()
    for i in range(5):
        s.add(ev(f"doc:a#{i}", f"A{i}", rank=i + 1, doc="a"), "q1")
    s.add(ev("api:x", "api fact", rank=9, stype="api"), "q2")
    ctx = assemble_context(s, max_items=3, max_per_doc=2)
    ids = [ne.evidence.id for ne in ctx]
    assert sum(1 for i in ids if i.startswith("doc:a")) <= 2
    assert "api:x" in ids and len(ids) == 3


def _ctx() -> list[NumberedEvidence]:
    return [NumberedEvidence(n=1, evidence=ev("doc:a#0", "Hotel cap is 250 USD.", doc="a")),
            NumberedEvidence(n=2, evidence=ev("doc:b#0", "Per diem is 75 USD.", doc="b"))]


def test_precheck_flags_missing_and_invalid_citations() -> None:
    draft = DraftAnswer(claims=[Claim(text="x", citations=[]), Claim(text="y", citations=[7]),
                                Claim(text="z", citations=[1])])
    pre = precheck(draft, _ctx())
    assert set(pre) == {0, 1} and all(v.verdict == "unsupported" for v in pre.values())


def test_merge_treats_skipped_claims_as_unsupported() -> None:
    draft = DraftAnswer(claims=[Claim(text="a", citations=[1]), Claim(text="b", citations=[2])])
    merged = merge_verdicts(draft, {}, [ClaimVerdict(claim_index=0, verdict="supported")])
    assert [v.verdict for v in merged] == ["supported", "unsupported"]


def test_finalize_renumbers_citations_by_first_use() -> None:
    draft = DraftAnswer(claims=[Claim(text="Per diem is 75 USD.", citations=[2]),
                                Claim(text="Hotel cap is 250 USD.", citations=[1, 2])])
    verdicts = [ClaimVerdict(claim_index=0, verdict="supported"),
                ClaimVerdict(claim_index=1, verdict="supported")]
    final = finalize(draft, verdicts, _ctx())
    assert final.outcome == "answered"
    assert final.text == "Per diem is 75 USD. [1] Hotel cap is 250 USD. [2] [1]"
    assert [(c.n, c.evidence_id) for c in final.citations] == [(1, "doc:b#0"), (2, "doc:a#0")]
    assert final.citations[0].chunk_id == "b#0"


def test_finalize_removes_unsupported_and_says_so() -> None:
    draft = DraftAnswer(claims=[Claim(text="Hotel cap is 250 USD.", citations=[1]),
                                Claim(text="The CEO likes blue.", citations=[2])],
                        not_found=["What is the wifi password?"])
    verdicts = [ClaimVerdict(claim_index=0, verdict="supported"),
                ClaimVerdict(claim_index=1, verdict="unsupported")]
    final = finalize(draft, verdicts, _ctx())
    assert final.outcome == "partial"
    assert "CEO" not in final.text
    assert "Could not verify 1 statement" in final.text and "wifi password" in final.text
    assert final.unverified_count == 1


def test_finalize_with_nothing_supported_is_not_found() -> None:
    draft = DraftAnswer(claims=[Claim(text="Made up.", citations=[1])])
    final = finalize(draft, [ClaimVerdict(claim_index=0, verdict="unsupported")], _ctx())
    assert final.outcome == "not_found"
    assert final.text.startswith(NOT_FOUND_TEXT) and "Made up" not in final.text
    assert final.citations == []
