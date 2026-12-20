from __future__ import annotations

from ara.accounting import Pricing, UsageMeter
from ara.llm.fake import HeuristicFakeModel, route, split_question
from evals.run_eval import GATES, check_gates, load_dataset, run_eval


def test_split_multi_part_questions() -> None:
    assert split_question("What is X, and who owns Y?") == ["What is X?", "Who owns Y?"]
    assert split_question("What is X? Also, what is Y?") == ["What is X?", "What is Y?"]
    assert split_question("Is salt and pepper allowed?") == ["Is salt and pepper allowed?"]


def test_routing_rules() -> None:
    assert route("What is the status of ticket INC-1042?") == ["call_api"]
    assert route("What is Priya Raman's email?") == ["call_api"]
    assert route("What is the on-call manager's email?") == ["vector_search", "call_api"]
    assert route("What is the latest FrameworkX release?") == ["web_search"]
    assert route("How long is parental leave?") == ["vector_search"]


async def test_plan_resolves_pronouns_for_multi_hop() -> None:
    plan = await HeuristicFakeModel().plan(
        "Who is the escalation manager in the runbook, and what is their email?",
        UsageMeter(Pricing(0, 0, 0, 0, 0)))
    assert len(plan.sub_questions) == 2
    assert "escalation manager in the runbook's email" in plan.sub_questions[1].question
    assert plan.sub_questions[1].tools == ["vector_search", "call_api"]


def test_dataset_covers_required_categories() -> None:
    items = load_dataset()
    cats = {i["category"] for i in items}
    assert {"single_hop", "multi_hop", "needs_web", "needs_api", "unanswerable"} <= cats
    assert 18 <= len(items) <= 25
    assert len({i["id"] for i in items}) == len(items)


async def test_offline_eval_passes_gates() -> None:
    scores, summary = await run_eval()
    assert check_gates(summary) == [], summary
    assert set(GATES) <= set(summary)
    # the re-query case really re-queried, and unanswerables abstained
    by_id = {s.id: s for s in scores}
    assert by_id["s7"].requery_rounds >= 1
    assert all(by_id[i].abstained for i in ("u1", "u2", "u3"))
