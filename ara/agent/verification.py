"""Claim verification and answer finalisation.

Two layers:

1. ``precheck`` - deterministic, free: a claim with no citations, or citing a number that is
   not in the context, is unsupported without asking the model.
2. The model verifier (``ReasoningModel.verify``) judges the remaining claims against the
   text of the evidence they cite - and only that evidence.

``finalize`` keeps supported claims, renumbers citations by first use, and says plainly what
could not be verified or found. With nothing supported it returns "not found" rather than a
guess.
"""

from __future__ import annotations

from ara.domain import (
    Citation,
    Claim,
    ClaimVerdict,
    DraftAnswer,
    FinalAnswer,
    NumberedEvidence,
    Outcome,
)

NOT_FOUND_TEXT = "I couldn't find a reliable answer to this in the sources available to you."


def precheck(draft: DraftAnswer, context: list[NumberedEvidence]) -> dict[int, ClaimVerdict]:
    valid = {ne.n for ne in context}
    out: dict[int, ClaimVerdict] = {}
    for i, claim in enumerate(draft.claims):
        if not claim.citations:
            out[i] = ClaimVerdict(claim_index=i, verdict="unsupported", reason="no citation",
                                  checked_by="precheck")
        elif any(n not in valid for n in claim.citations):
            out[i] = ClaimVerdict(claim_index=i, verdict="unsupported",
                                  reason="cites evidence that is not in the context",
                                  checked_by="precheck")
    return out


def merge_verdicts(
    draft: DraftAnswer, pre: dict[int, ClaimVerdict], model_verdicts: list[ClaimVerdict]
) -> list[ClaimVerdict]:
    """One verdict per claim. Pre-check wins; a claim the model skipped is unsupported."""
    by_idx = {v.claim_index: v for v in model_verdicts if 0 <= v.claim_index < len(draft.claims)}
    out = []
    for i in range(len(draft.claims)):
        if i in pre:
            out.append(pre[i])
        elif i in by_idx:
            out.append(by_idx[i].model_copy(update={"checked_by": "model"}))
        else:
            out.append(ClaimVerdict(claim_index=i, verdict="unsupported",
                                    reason="verifier returned no verdict", checked_by="precheck"))
    return out


def finalize(
    draft: DraftAnswer, verdicts: list[ClaimVerdict], context: list[NumberedEvidence]
) -> FinalAnswer:
    by_n = {ne.n: ne.evidence for ne in context}
    supported = [draft.claims[v.claim_index] for v in verdicts if v.verdict == "supported"]
    unverified = sum(1 for v in verdicts if v.verdict == "unsupported")

    if not supported:
        lines = [NOT_FOUND_TEXT]
        if draft.not_found:
            lines.append("Not found: " + "; ".join(draft.not_found))
        if unverified:
            lines.append(f"{unverified} statement(s) were withheld because the cited evidence "
                         "did not support them.")
        return FinalAnswer(text="\n".join(lines), outcome="not_found",
                           unverified_count=unverified, not_found=draft.not_found)

    # Renumber citations in order of first appearance: [1], [2], ...
    renum: dict[int, int] = {}
    claims: list[Claim] = []
    for c in supported:
        new = []
        for n in c.citations:
            if n not in renum:
                renum[n] = len(renum) + 1
            if renum[n] not in new:
                new.append(renum[n])
        claims.append(Claim(text=c.text.strip(), citations=new))

    citations = []
    for old, new_n in sorted(renum.items(), key=lambda kv: kv[1]):
        ev = by_n[old]
        citations.append(Citation(
            n=new_n, evidence_id=ev.id, source_type=ev.source_type, title=ev.title,
            snippet=ev.text[:1500], chunk_id=ev.chunk_id, doc_id=ev.doc_id,
            location=ev.location, url=ev.url,
            api_function=ev.api_function, api_args=ev.api_args,
        ))

    body = " ".join(f"{c.text}{''.join(f' [{n}]' for n in c.citations)}" for c in claims)
    caveats = []
    if draft.not_found:
        caveats.append("Not found in the available sources: " + "; ".join(draft.not_found))
    if unverified:
        caveats.append(f"Could not verify {unverified} statement(s); they were removed.")
    outcome: Outcome = "partial" if caveats else "answered"
    text = body + ("\n\n" + "\n".join(caveats) if caveats else "")
    return FinalAnswer(text=text, outcome=outcome, claims=claims, citations=citations,
                       unverified_count=unverified, not_found=draft.not_found)
