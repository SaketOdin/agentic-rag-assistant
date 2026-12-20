"""The Claude adapter's request shape and stop-reason handling, against recorded requests and
responses built from the installed SDK's types. No network."""

from __future__ import annotations

import json

import pytest

from ara.accounting import Pricing, UsageMeter
from ara.adapters.api_registry import FakeBackend, build_sample_registry
from ara.agent.tools import build_tool_specs
from ara.domain import Plan, RequeryInstruction, SubQuestion, ToolResult
from ara.llm.claude import FALLBACK_BETA, ClaudeReasoningModel
from ara.llm.errors import ModelError, ModelRefusal, ModelTruncated
from tests.conftest import ROOT
from tests.fake_anthropic import FakeAnthropic, msg, text, thinking, tool_use

REGISTRY = build_sample_registry(FakeBackend.from_file(ROOT / "data" / "api_fixtures.json"))
SPECS = build_tool_specs(REGISTRY)
PLAN = Plan(sub_questions=[SubQuestion(id="q1", question="What is the hotel cap?", tools=["vector_search"])])
SAMPLING = ("temperature", "top_p", "top_k")


def model(client: FakeAnthropic, **kw: object) -> ClaudeReasoningModel:
    return ClaudeReasoningModel("claude-opus-5-5", "medium", 16000, 32000, REGISTRY.describe(),
                                client=client, **kw)  # type: ignore[arg-type]


def meter() -> UsageMeter:
    return UsageMeter(Pricing(4, 20, 5, 0.2, 10))


def assert_common_conventions(kw: dict[str, object]) -> None:
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["output_config"]["effort"] == "medium"  # type: ignore[index]
    system = kw["system"]
    assert system[0]["cache_control"] == {"type": "ephemeral"}  # type: ignore[index]
    assert not any(k in kw for k in SAMPLING)  # sampling params are not sent
    assert "budget_tokens" not in json.dumps(kw, default=str)
    assert kw["messages"][-1]["role"] == "user"  # type: ignore[index]  # never an assistant prefill


async def test_structured_call_follows_api_conventions() -> None:
    plan_json = {"rationale": "r", "sub_questions": [
        {"id": "q1", "question": "hotel cap?", "tools": ["vector_search"]}]}
    client = FakeAnthropic([msg([thinking(), text(json.dumps(plan_json))])])
    m = meter()
    plan = await model(client).plan("What is the hotel cap?", m)
    assert plan.sub_questions[0].tools == ["vector_search"]
    kw = client.calls[0]
    assert_common_conventions(kw)
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "tools" not in kw and "tool_choice" not in kw
    assert m.summary().by_phase["plan"]["cache_read_input_tokens"] == 800


async def test_fallbacks_can_be_disabled() -> None:
    client = FakeAnthropic([msg([text('{"rationale": "", "sub_questions": []}')])])
    plan = await model(client, fallbacks=False).plan("hi", meter())
    assert "betas" not in client.calls[0] and "fallbacks" not in client.calls[0]
    assert plan.sub_questions[0].question == "hi"  # empty plan falls back to the question itself


async def test_refusal_is_raised_with_category() -> None:
    client = FakeAnthropic([msg([], "refusal", stop_details={"type": "refusal", "category": "cyber"})])
    with pytest.raises(ModelRefusal) as exc:
        await model(client).plan("x", meter())
    assert exc.value.category == "cyber"


async def test_max_tokens_is_raised_not_parsed() -> None:
    client = FakeAnthropic([msg([text('{"rationale": "trunc')], "max_tokens")])
    with pytest.raises(ModelTruncated):
        await model(client).plan("x", meter())


async def test_invalid_json_is_a_model_error() -> None:
    client = FakeAnthropic([msg([text("not json")])])
    with pytest.raises(ModelError):
        await model(client).compose("q", PLAN, [], meter())


async def test_research_tools_are_strict_eager_and_cached() -> None:
    client = FakeAnthropic([msg([text("done")])])
    session = model(client).research("q", PLAN, SPECS)
    await session.next_turn(meter())
    kw = client.calls[0]
    assert_common_conventions(kw)
    assert kw["tool_choice"] == {"type": "auto"}
    tools = kw["tools"]
    assert [t["name"] for t in tools] == ["vector_search", "web_search", "call_api"]
    assert all(t["strict"] is True and t["eager_input_streaming"] is True for t in tools)
    assert "cache_control" not in tools[0] and tools[-1]["cache_control"] == {"type": "ephemeral"}
    assert kw["max_tokens"] == 32000


async def test_manual_loop_passes_content_back_unchanged() -> None:
    first = msg([thinking("sig-1"), text("Searching."),
                 tool_use("toolu_1", "vector_search", {"query": "hotel cap", "top_k": 3}),
                 tool_use("toolu_2", "web_search", {"query": "news"})], "tool_use")
    client = FakeAnthropic([first, msg([thinking("sig-2"), text("Found it.")])])
    session = model(client).research("q", PLAN, SPECS)

    turn = await session.next_turn(meter())
    assert [c.id for c in turn.tool_calls] == ["toolu_1", "toolu_2"]
    session.add_tool_results([ToolResult(call_id="toolu_1", content="r1"),
                              ToolResult(call_id="toolu_2", content="err", is_error=True)])
    done = await session.next_turn(meter())
    assert done.tool_calls == [] and done.text == "Found it."

    sent = client.calls[1]["messages"]
    assert sent[1]["role"] == "assistant"
    assert sent[1]["content"] is first.content  # identical objects, thinking block included
    assert sent[1]["content"][0].type == "thinking" and sent[1]["content"][0].signature == "sig-1"
    results = sent[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_1", "toolu_2"]  # one message, all results
    assert results[1]["is_error"] is True


async def test_truncated_tool_turn_is_never_executed() -> None:
    client = FakeAnthropic([msg([tool_use("toolu_1", "vector_search", {"query": "ho"})], "max_tokens")])
    session = model(client).research("q", PLAN, SPECS)
    with pytest.raises(ModelTruncated):
        await session.next_turn(meter())
    assert len(session.messages) == 1  # the truncated turn was not appended


async def test_research_refusal_raises() -> None:
    client = FakeAnthropic([msg([], "refusal")])
    with pytest.raises(ModelRefusal):
        await model(client).research("q", PLAN, SPECS).next_turn(meter())


async def test_unparseable_streamed_tool_input_is_reissued() -> None:
    client = FakeAnthropic([ValueError("bad partial json"), msg([text("ok")])])
    turn = await model(client).research("q", PLAN, SPECS).next_turn(meter())
    assert turn.text == "ok" and len(client.calls) == 2


async def test_pause_turn_is_surfaced_for_resumption() -> None:
    client = FakeAnthropic([msg([text("still working")], "pause_turn")])
    turn = await model(client).research("q", PLAN, SPECS).next_turn(meter())
    assert turn.paused and turn.tool_calls == []


async def test_instructions_append_to_conversation() -> None:
    client = FakeAnthropic([msg([text("done")])])
    session = model(client).research("q", PLAN, SPECS)
    await session.next_turn(meter())
    session.add_instruction(RequeryInstruction(reason="insufficient_evidence", queries=["hotel cap"]))
    assert session.messages[-1]["role"] == "user"
    assert "hotel cap" in session.messages[-1]["content"][0]["text"]
    # Unsent tool results + instruction share one user message (roles must alternate).
    session.add_tool_results([ToolResult(call_id="t", content="x")])
    session.messages.pop(-2)  # simulate: assistant turn, then results
    session.add_instruction(RequeryInstruction(reason="unsupported_claims", claims=["c"]))
    last = session.messages[-1]["content"]
    assert last[0]["type"] == "tool_result" and last[-1]["type"] == "text"


async def test_verify_parses_verdicts() -> None:
    from ara.domain import Claim, DraftAnswer

    body = {"verdicts": [{"claim_index": 0, "verdict": "unsupported", "reason": "not stated"}]}
    client = FakeAnthropic([msg([text(json.dumps(body))])])
    draft = DraftAnswer(claims=[Claim(text="x", citations=[1])])
    verdicts = await model(client).verify("q", draft, [], [0], meter())
    assert verdicts[0].verdict == "unsupported"


async def test_full_run_through_orchestrator_with_claude_adapter() -> None:
    """Plan -> streamed tool turn -> end turn -> assess -> compose -> verify, all via the adapter."""
    from tests.conftest import ALICE, make_settings, ready_container

    plan_json = {"rationale": "r", "sub_questions": [
        {"id": "q1", "question": "What is the hotel cap?", "tools": ["vector_search"]}]}
    responses = [
        msg([text(json.dumps(plan_json))]),
        msg([thinking(), tool_use("toolu_1", "vector_search", {"query": "hotel cap per night", "top_k": 3})],
            "tool_use"),
        msg([thinking(), text("Found the hotel cap in [doc:travel-expense-policy#1].")]),
        msg([text(json.dumps({"sufficient": True, "missing": [], "follow_up_queries": [], "reason": "ok"}))]),
        msg([text(json.dumps({"claims": [
            {"text": "The hotel cap is 250 USD per night in most cities.", "citations": [1]},
            {"text": "Hotels must be five-star.", "citations": [1]}], "not_found": []}))]),
        msg([text(json.dumps({"verdicts": [
            {"claim_index": 0, "verdict": "supported", "reason": "stated"},
            {"claim_index": 1, "verdict": "unsupported", "reason": "not stated"}]}))]),
        # repair round: one more research turn, then compose + verify again
        msg([text("No evidence for five-star hotels.")]),
        msg([text(json.dumps({"claims": [
            {"text": "The hotel cap is 250 USD per night in most cities.", "citations": [1]}],
            "not_found": []}))]),
        msg([text(json.dumps({"verdicts": [{"claim_index": 0, "verdict": "supported", "reason": "ok"}]}))]),
    ]
    client = FakeAnthropic(responses)
    c = await ready_container(make_settings(), model=model(client))
    trace = await c.agent.run("What is the hotel cap?", ALICE)

    assert trace.final is not None and trace.final.outcome == "answered"
    assert trace.final.text == "The hotel cap is 250 USD per night in most cities. [1]"
    assert trace.final.citations[0].doc_id == "travel-expense-policy"
    assert trace.requery_rounds == 1 and not client.messages.responses
    research_calls = [k for k in client.calls if "tools" in k]
    assert len(research_calls) == 3
    # the repair instruction went into the same conversation, after the model's end turn
    last = research_calls[-1]["messages"]
    assert [m["role"] for m in last] == ["user", "assistant", "user", "assistant", "user"]
    assert "five-star" in last[-1]["content"][0]["text"]
    assert trace.usage.cost_usd > 0 and trace.usage.total["calls"] == 9


def test_real_client_is_never_constructed_in_tests() -> None:
    with pytest.raises(AssertionError):
        ClaudeReasoningModel("claude-opus-5-5", "medium", 1, 1, "")
