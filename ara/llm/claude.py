"""Claude adapter for the ``ReasoningModel`` port (official ``anthropic`` SDK).

Conventions followed on every request:

* ``client.beta.messages`` with ``betas=["server-side-fallback-2026-07-01"]`` and
  ``fallbacks="default"``: if a safety classifier declines, the API re-runs the request on a
  fallback model inside the same call.
* ``model="claude-opus-5-5"``, ``thinking={"type": "adaptive"}``,
  ``output_config={"effort": ...}``. No ``budget_tokens``, no sampling parameters, no
  assistant prefill, ``tool_choice`` left on ``auto``.
* The static system prompt (and, in the research loop, the tool list) carries
  ``cache_control`` so repeated runs read it from the prompt cache.
* ``stop_reason`` is checked before content is used: ``refusal`` -> ``ModelRefusal``;
  ``max_tokens`` / ``model_context_window_exceeded`` -> ``ModelTruncated`` (tool calls from a
  truncated turn are never executed); ``pause_turn`` -> resume.

The research loop is a *manual* tool loop: assistant content (including thinking blocks) is
appended back unchanged, and all tool results for a turn go back in one user message. Turns
are streamed (so long turns don't hit HTTP timeouts) with ``eager_input_streaming`` on the
client tools; because that disables server-side input validation, the ``ToolExecutor``
validates every input against its schema before running it.
"""

from __future__ import annotations

import json
from typing import Any

import structlog
from pydantic import ValidationError

from ara.accounting import TokenUsage, UsageMeter
from ara.domain import (
    ClaimVerdict,
    DraftAnswer,
    ModelTurn,
    NumberedEvidence,
    Plan,
    RequeryInstruction,
    SubQuestion,
    Sufficiency,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from ara.llm import prompts
from ara.llm.errors import ModelError, ModelRefusal, ModelTruncated

log = structlog.get_logger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
_TRUNCATED = ("max_tokens", "model_context_window_exceeded")


def _cached_system(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def _check_stop(resp: Any) -> None:
    if resp.stop_reason == "refusal":
        details = getattr(resp, "stop_details", None)
        raise ModelRefusal(getattr(details, "category", None) if details else None)
    if resp.stop_reason in _TRUNCATED:
        raise ModelTruncated(f"output truncated (stop_reason={resp.stop_reason})")


def _text_of(resp: Any) -> str:
    return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")


class ClaudeReasoningModel:
    def __init__(
        self,
        model: str,
        effort: str,
        max_tokens: int,
        research_max_tokens: int,
        api_functions: str,
        fallbacks: bool = True,
        eager_input_streaming: bool = True,
        client: Any = None,
    ) -> None:
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic()  # zero-arg: API key env var or `ant auth login` profile
        self._client = client
        self.name = model
        self._effort = effort
        self._max_tokens = max_tokens
        self._research_max_tokens = research_max_tokens
        self._api_functions = api_functions
        self._fallbacks = fallbacks
        self._eager = eager_input_streaming

    def common_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": self.name, "thinking": {"type": "adaptive"}}
        if self._fallbacks:
            kw["betas"] = [FALLBACK_BETA]
            kw["fallbacks"] = "default"
        return kw

    async def _structured(
        self, phase: str, system: str, user: str, schema: dict[str, Any], meter: UsageMeter
    ) -> dict[str, Any]:
        resp = await self._client.beta.messages.create(
            **self.common_kwargs(),
            max_tokens=self._max_tokens,
            output_config={"effort": self._effort,
                           "format": {"type": "json_schema", "schema": schema}},
            system=_cached_system(system),
            messages=[{"role": "user", "content": user}],
        )
        meter.record(phase, TokenUsage.from_api(resp.usage))
        _check_stop(resp)
        try:
            data = json.loads(_text_of(resp))
        except json.JSONDecodeError as exc:
            raise ModelError(f"{phase}: response was not valid JSON") from exc
        if not isinstance(data, dict):
            raise ModelError(f"{phase}: expected a JSON object")
        return data

    async def plan(self, question: str, meter: UsageMeter) -> Plan:
        data = await self._structured(
            "plan", prompts.PLAN_SYSTEM,
            prompts.render_plan_prompt(question, self._api_functions), prompts.PLAN_SCHEMA, meter,
        )
        try:
            plan = Plan.model_validate(data)
        except ValidationError as exc:
            raise ModelError(f"plan: {exc}") from exc
        if not plan.sub_questions:
            plan = Plan(sub_questions=[SubQuestion(id="q1", question=question)], rationale=plan.rationale)
        return plan

    def research(self, question: str, plan: Plan, tools: list[ToolSpec]) -> ClaudeResearchSession:
        return ClaudeResearchSession(self, question, plan, tools)

    async def assess(
        self, question: str, plan: Plan, context: list[NumberedEvidence], meter: UsageMeter
    ) -> Sufficiency:
        data = await self._structured(
            "assess", prompts.ASSESS_SYSTEM,
            prompts.render_assess_prompt(question, plan, context), prompts.ASSESS_SCHEMA, meter,
        )
        return Sufficiency.model_validate(data)

    async def compose(
        self, question: str, plan: Plan, context: list[NumberedEvidence], meter: UsageMeter
    ) -> DraftAnswer:
        data = await self._structured(
            "compose", prompts.COMPOSE_SYSTEM,
            prompts.render_compose_prompt(question, plan, context), prompts.COMPOSE_SCHEMA, meter,
        )
        return DraftAnswer.model_validate(data)

    async def verify(
        self,
        question: str,
        draft: DraftAnswer,
        context: list[NumberedEvidence],
        claim_indexes: list[int],
        meter: UsageMeter,
    ) -> list[ClaimVerdict]:
        data = await self._structured(
            "verify", prompts.VERIFY_SYSTEM,
            prompts.render_verify_prompt(draft, context, claim_indexes), prompts.VERIFY_SCHEMA, meter,
        )
        return [ClaimVerdict.model_validate(v) for v in data.get("verdicts", [])]


class ClaudeResearchSession:
    """Manual tool loop state. ``messages`` is the exact conversation sent to the API."""

    MAX_STREAM_RETRIES = 1

    def __init__(self, model: ClaudeReasoningModel, question: str, plan: Plan, tools: list[ToolSpec]) -> None:
        self._m = model
        self.messages: list[dict[str, Any]] = [
            {"role": "user", "content": prompts.render_research_prompt(question, plan)}
        ]
        self.tools: list[dict[str, Any]] = []
        for spec in tools:
            tool: dict[str, Any] = {
                "name": spec.name,
                "description": spec.description,
                "input_schema": spec.input_schema,
                "strict": True,
            }
            if model._eager:
                tool["eager_input_streaming"] = True
            self.tools.append(tool)
        if self.tools:
            self.tools[-1]["cache_control"] = {"type": "ephemeral"}  # caches tools + system

    async def next_turn(self, meter: UsageMeter) -> ModelTurn:
        final = None
        for attempt in range(self.MAX_STREAM_RETRIES + 1):
            try:
                async with self._m._client.beta.messages.stream(
                    **self._m.common_kwargs(),
                    max_tokens=self._m._research_max_tokens,
                    output_config={"effort": self._m._effort},
                    system=_cached_system(prompts.RESEARCH_SYSTEM),
                    tools=self.tools,
                    tool_choice={"type": "auto"},
                    messages=self.messages,
                ) as stream:
                    final = await stream.get_final_message()
                break
            except ValueError as exc:
                # The SDK could not parse a streamed tool input at all (possible with eager
                # input streaming). There is no complete tool_use block to answer, so re-issue.
                # Typed API errors (rate limit, auth, ...) are not ValueErrors and propagate.
                log.warning("research_stream_parse_error", attempt=attempt, error=str(exc))
                if attempt == self.MAX_STREAM_RETRIES:
                    raise ModelError("could not parse streamed tool input") from exc
        assert final is not None
        meter.record("research", TokenUsage.from_api(final.usage))
        _check_stop(final)  # refusal / truncation: never run this turn's tools

        # Pass the assistant content back unchanged - thinking blocks included.
        self.messages.append({"role": "assistant", "content": final.content})
        text = _text_of(final)
        if final.stop_reason == "pause_turn":
            return ModelTurn(text=text, paused=True)
        calls = [
            ToolCall(id=b.id, name=b.name, input=dict(b.input))
            for b in final.content
            if getattr(b, "type", None) == "tool_use"
        ]
        return ModelTurn(text=text, tool_calls=calls if final.stop_reason == "tool_use" else [])

    def add_tool_results(self, results: list[ToolResult]) -> None:
        # All results for one turn go back in a single user message.
        self.messages.append({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": r.call_id, "content": r.content,
                 "is_error": r.is_error}
                for r in results
            ],
        })

    def add_instruction(self, instruction: RequeryInstruction) -> None:
        block = {"type": "text", "text": prompts.render_instruction(instruction)}
        last = self.messages[-1]
        if last["role"] == "user":
            content = last["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            last["content"] = [*content, block]  # text after tool_result blocks is allowed
        else:
            self.messages.append({"role": "user", "content": [block]})
