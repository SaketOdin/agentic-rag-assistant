"""A fully scripted ReasoningModel for orchestrator edge-case tests."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

from ara.accounting import TokenUsage, UsageMeter
from ara.domain import (
    Claim,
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

Turn = ModelTurn | Exception


_ids = itertools.count(1)


def call(name: str, **args: Any) -> ToolCall:
    return ToolCall(id=f"call_{next(_ids)}", name=name, input=args)


def search(query: str, top_k: int = 5) -> ToolCall:
    return call("vector_search", query=query, top_k=top_k)


class ScriptedSession:
    def __init__(self, turns: Sequence[Turn]) -> None:
        self.turns = list(turns)
        self.results: list[list[ToolResult]] = []
        self.instructions: list[RequeryInstruction] = []

    async def next_turn(self, meter: UsageMeter) -> ModelTurn:
        meter.record("research", TokenUsage(input_tokens=100, output_tokens=20, calls=1))
        if not self.turns:
            return ModelTurn(text="done")
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn

    def add_tool_results(self, results: list[ToolResult]) -> None:
        self.results.append(results)

    def add_instruction(self, instruction: RequeryInstruction) -> None:
        self.instructions.append(instruction)


class ScriptedModel:
    name = "scripted"

    def __init__(
        self,
        turns: Sequence[Turn],
        *,
        plan: Plan | None = None,
        sufficiency: list[Sufficiency] | None = None,
        drafts: list[DraftAnswer | Callable[[list[NumberedEvidence]], DraftAnswer]] | None = None,
        verdict: Callable[[DraftAnswer, int, list[NumberedEvidence]], bool] | None = None,
        plan_error: Exception | None = None,
    ) -> None:
        self.session = ScriptedSession(turns)
        self._plan = plan or Plan(sub_questions=[SubQuestion(id="q1", question="q", tools=["vector_search"])])
        self._suff = list(sufficiency or [])
        self._drafts = list(drafts or [])
        self._verdict = verdict or (lambda d, i, ctx: True)
        self._plan_error = plan_error
        self.compose_calls = 0
        self.verify_calls: list[list[int]] = []

    async def plan(self, question: str, meter: UsageMeter) -> Plan:
        meter.record("plan", TokenUsage(input_tokens=50, output_tokens=10, calls=1))
        if self._plan_error:
            raise self._plan_error
        return self._plan

    def research(self, question: str, plan: Plan, tools: list[ToolSpec]) -> ScriptedSession:
        return self.session

    async def assess(self, question: str, plan: Plan, context: list[NumberedEvidence],
                     meter: UsageMeter) -> Sufficiency:
        return self._suff.pop(0) if self._suff else Sufficiency(sufficient=True)

    async def compose(self, question: str, plan: Plan, context: list[NumberedEvidence],
                      meter: UsageMeter) -> DraftAnswer:
        self.compose_calls += 1
        d = self._drafts.pop(0) if self._drafts else DraftAnswer(
            claims=[Claim(text=context[0].evidence.text[:80], citations=[1])])
        return d(context) if callable(d) else d

    async def verify(self, question: str, draft: DraftAnswer, context: list[NumberedEvidence],
                     claim_indexes: list[int], meter: UsageMeter) -> list[ClaimVerdict]:
        self.verify_calls.append(claim_indexes)
        return [
            ClaimVerdict(claim_index=i,
                         verdict="supported" if self._verdict(draft, i, context) else "unsupported")
            for i in claim_indexes
        ]
