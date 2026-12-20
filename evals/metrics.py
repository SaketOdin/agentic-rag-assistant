"""Eval metrics for one run against one labelled question.

* answer correctness - answerable: not abstained, every ``must_include`` string present and no
  ``must_exclude`` string; unanswerable: abstained (not_found / refused).
* citation precision - share of citations whose source (doc id, API function, web host) is a
  gold source. Answerable questions with at least one citation.
* citation recall - share of gold sources cited. Answerable questions.
* faithfulness - share of final claims whose content words appear (>= 80%) in the evidence
  they cite. A conservative lexical proxy: it can under-count paraphrases in live runs, but it
  cannot be fooled by the system's own verifier.
* refusal accuracy - abstained iff the question is unanswerable. All questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from ara.domain import Citation, RunTrace
from ara.text import content_terms

FAITHFUL_SUPPORT = 0.8


def citation_source_key(c: Citation) -> str:
    if c.source_type == "doc":
        return f"doc:{c.doc_id}"
    if c.source_type == "api":
        return f"api:{c.api_function}"
    return f"web:{urlparse(c.url or '').hostname or ''}"


@dataclass
class ItemScore:
    id: str
    category: str
    outcome: str
    abstained: bool
    correct: bool
    refusal_correct: bool
    citation_precision: float | None
    citation_recall: float | None
    faithfulness: float | None
    steps: int
    requery_rounds: int
    cost_usd: float
    answer: str


def score_item(item: dict[str, Any], trace: RunTrace) -> ItemScore:
    final = trace.final
    assert final is not None
    answerable = bool(item["answerable"])
    abstained = final.outcome in ("not_found", "refused", "error")
    text = final.text.lower()

    if answerable:
        correct = (not abstained
                   and all(s.lower() in text for s in item.get("must_include", []))
                   and not any(s.lower() in text for s in item.get("must_exclude", [])))
    else:
        correct = abstained

    gold = set(item.get("gold_sources", []))
    keys = [citation_source_key(c) for c in final.citations]
    precision = recall = None
    if answerable:
        recall = len(gold & set(keys)) / len(gold) if gold else None
        if keys:
            precision = sum(1 for k in keys if k in gold) / len(keys)

    faithfulness = None
    if final.claims:
        by_n = {c.n: c.snippet for c in final.citations}
        supported = 0
        for claim in final.claims:
            terms = content_terms(claim.text)
            cited = content_terms(" ".join(by_n.get(n, "") for n in claim.citations))
            if terms and len(terms & cited) / len(terms) >= FAITHFUL_SUPPORT:
                supported += 1
        faithfulness = supported / len(final.claims)

    return ItemScore(
        id=item["id"], category=item["category"], outcome=final.outcome, abstained=abstained,
        correct=correct, refusal_correct=abstained == (not answerable),
        citation_precision=precision, citation_recall=recall, faithfulness=faithfulness,
        steps=trace.steps_used, requery_rounds=trace.requery_rounds,
        cost_usd=trace.usage.cost_usd, answer=final.text,
    )


def _mean(values: list[float | None]) -> float | None:
    xs = [v for v in values if v is not None]
    return sum(xs) / len(xs) if xs else None


def aggregate(scores: list[ItemScore]) -> dict[str, Any]:
    by_cat: dict[str, list[ItemScore]] = {}
    for s in scores:
        by_cat.setdefault(s.category, []).append(s)
    return {
        "n": len(scores),
        "answer_correctness": _mean([float(s.correct) for s in scores]),
        "citation_precision": _mean([s.citation_precision for s in scores]),
        "citation_recall": _mean([s.citation_recall for s in scores]),
        "faithfulness": _mean([s.faithfulness for s in scores]),
        "refusal_accuracy": _mean([float(s.refusal_correct) for s in scores]),
        "mean_steps": _mean([float(s.steps) for s in scores]),
        "total_cost_usd": round(sum(s.cost_usd for s in scores), 6),
        "by_category": {c: _mean([float(s.correct) for s in ss]) for c, ss in sorted(by_cat.items())},
    }
