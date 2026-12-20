"""Orchestrator control flow with a scripted model: stop conditions, re-query, verification,
refusal handling, tracing and accounting."""

from __future__ import annotations

from ara.config import Settings
from ara.domain import (
    Claim,
    DraftAnswer,
    ModelTurn,
    NumberedEvidence,
    Plan,
    Principal,
    RunTrace,
    SubQuestion,
    Sufficiency,
)
from ara.llm.errors import ModelRefusal, ModelTruncated
from tests.conftest import ALICE, BOB, CAROL, make_settings, ready_container
from tests.scripted import ScriptedModel, call, search


async def run(
    model: ScriptedModel, settings: Settings | None = None, principal: Principal = ALICE, question: str = "q"
) -> RunTrace:
    c = await ready_container(settings or make_settings(), model=model)
    return await c.agent.run(question, principal)


def event_types(trace: RunTrace) -> list[str]:
    return [e.type for e in trace.events]


async def test_happy_path_trace_contains_plan_tools_verdicts_and_answer() -> None:
    model = ScriptedModel([ModelTurn(tool_calls=[search("hotel cap per night")]), ModelTurn(text="done")])
    trace = await run(model)
    assert trace.final is not None and trace.final.outcome == "answered"
    assert trace.plan is not None and trace.steps_used == 2
    assert trace.tool_calls[0].name == "vector_search" and trace.tool_calls[0].status == "ok"
    assert trace.retrieved_ids and trace.context_ids
    assert trace.verdicts and trace.verdicts[0].verdict == "supported"
    assert trace.final.citations[0].chunk_id is not None
    assert event_types(trace)[:3] == ["run_started", "plan", "model_turn"]
    assert event_types(trace)[-2:] == ["answer", "done"]
    assert trace.stop_reason == "sufficient"


async def test_step_budget_stops_a_model_that_never_stops() -> None:
    forever = [ModelTurn(tool_calls=[search(f"query {i}")]) for i in range(50)]
    trace = await run(ScriptedModel(forever), make_settings(max_steps=3, max_requery_rounds=0))
    assert trace.steps_used == 3
    assert "budget_exhausted" in event_types(trace)
    assert trace.final is not None and trace.final.outcome in ("answered", "partial")


async def test_insufficient_evidence_triggers_bounded_requery() -> None:
    model = ScriptedModel(
        [ModelTurn(tool_calls=[search("annual leave")]), ModelTurn(text="done"),
         ModelTurn(tool_calls=[search("hotel cap")]), ModelTurn(text="done")],
        sufficiency=[Sufficiency(sufficient=False, missing=["q1"], follow_up_queries=["hotel cap"]),
                     Sufficiency(sufficient=True)],
    )
    trace = await run(model)
    assert trace.requery_rounds == 1
    instr = model.session.instructions[0]
    assert instr.reason == "insufficient_evidence" and instr.queries == ["hotel cap"]
    assert instr.missing_sub_questions == ["q"]
    assert "requery" in event_types(trace)


async def test_requery_rounds_are_capped() -> None:
    never = Sufficiency(sufficient=False, missing=["q1"], follow_up_queries=["again"])
    turns = [ModelTurn(tool_calls=[search("leave")]), ModelTurn(text="done")] * 10
    model = ScriptedModel(turns, sufficiency=[never] * 10)
    trace = await run(model, make_settings(max_requery_rounds=2, max_steps=20))
    assert trace.requery_rounds == 2
    assert trace.stop_reason == "requery_limit"
    assert len(model.session.instructions) == 2


async def test_unsupported_claim_is_requeried_then_removed() -> None:
    def draft(ctx: list[NumberedEvidence]) -> DraftAnswer:
        return DraftAnswer(claims=[Claim(text=ctx[0].evidence.text[:60], citations=[1]),
                                   Claim(text="The CEO's favourite colour is blue.", citations=[1])])

    model = ScriptedModel(
        [ModelTurn(tool_calls=[search("hotel cap")]), ModelTurn(text="done"),
         ModelTurn(tool_calls=[search("CEO favourite colour")]), ModelTurn(text="nothing found")],
        drafts=[draft, draft],
        verdict=lambda d, i, ctx: "CEO" not in d.claims[i].text,
    )
    trace = await run(model)
    assert model.compose_calls == 2  # re-composed after the repair round
    assert model.session.instructions[-1].reason == "unsupported_claims"
    assert model.session.instructions[-1].claims == ["The CEO's favourite colour is blue."]
    assert trace.final is not None and trace.final.outcome == "partial"
    assert "blue" not in trace.final.text and trace.final.unverified_count == 1


async def test_claims_without_citations_never_reach_the_model_verifier() -> None:
    model = ScriptedModel(
        [ModelTurn(tool_calls=[search("hotel cap")])],
        drafts=[DraftAnswer(claims=[Claim(text="uncited", citations=[]),
                                    Claim(text="bad ref", citations=[99])])] * 2,
    )
    trace = await run(model, make_settings(max_requery_rounds=0))
    assert model.verify_calls == []  # both failed the deterministic pre-check
    assert trace.final is not None and trace.final.outcome == "not_found"
    assert all(v.checked_by == "precheck" for v in trace.verdicts)


async def test_no_evidence_means_not_found_without_composing() -> None:
    model = ScriptedModel([ModelTurn(text="I have no tools to call")])
    trace = await run(model, make_settings(max_requery_rounds=0))
    assert trace.final is not None and trace.final.outcome == "not_found"
    assert model.compose_calls == 0


async def test_refusal_during_research_ends_run_as_refused() -> None:
    trace = await run(ScriptedModel([ModelRefusal("cyber")]))
    assert trace.final is not None and trace.final.outcome == "refused"
    assert trace.stop_reason == "refusal" and trace.status == "done"


async def test_truncated_output_is_an_error_not_an_answer() -> None:
    trace = await run(ScriptedModel([], plan_error=ModelTruncated("max_tokens")))
    assert trace.final is not None and trace.final.outcome == "error"


async def test_acl_applies_inside_the_agent_loop() -> None:
    turns = [ModelTurn(tool_calls=[search("Project Falcon approved budget")]), ModelTurn(text="done")]
    bob = await run(ScriptedModel(list(turns)), principal=BOB)
    carol = await run(ScriptedModel(list(turns)), principal=CAROL)
    assert not any("project-falcon" in i for i in bob.retrieved_ids)
    assert any("project-falcon" in i for i in carol.retrieved_ids)


async def test_parallel_tool_calls_and_multi_source_provenance() -> None:
    model = ScriptedModel(
        [ModelTurn(tool_calls=[
            search("PAY-5021 failover flag"),
            call("web_search", query="CloudVendor eu-west incident status page"),
            call("call_api", function="get_ticket_status", arguments={"ticket_id": "INC-1042"}),
        ]), ModelTurn(text="done")],
        plan=Plan(sub_questions=[SubQuestion(id="q1", question="q")]),
    )
    trace = await run(model)
    kinds = {i.split(":")[0] for i in trace.context_ids}
    assert kinds == {"doc", "web", "api"}
    assert len(model.session.results[0]) == 3  # all results returned together, in one turn


async def test_usage_and_cost_are_accounted_per_phase() -> None:
    model = ScriptedModel([ModelTurn(tool_calls=[search("leave")]), ModelTurn(text="done")])
    trace = await run(model)
    by_phase = trace.usage.by_phase
    assert by_phase["plan"]["input_tokens"] == 50 and by_phase["research"]["calls"] == 2
    # 50+200 input @ $4/M + 10+40 output @ $20/M
    assert abs(trace.usage.cost_usd - (250 * 4 + 50 * 20) / 1e6) < 1e-9


async def test_stream_yields_events_in_order() -> None:
    model = ScriptedModel([ModelTurn(tool_calls=[search("hotel cap")]), ModelTurn(text="done")])
    c = await ready_container(make_settings(), model=model)
    events = [e async for e in c.agent.stream("q", ALICE)]
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    types = [e["type"] for e in events]
    for expected in ["plan", "model_turn", "tool_result", "sufficiency", "draft", "verification", "answer"]:
        assert expected in types
    stored = await c.runs.get(events[0]["run_id"])
    assert stored is not None and [e.type for e in stored.events] == types
