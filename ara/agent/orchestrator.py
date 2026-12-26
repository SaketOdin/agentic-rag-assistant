"""The agent orchestrator: plan -> research loop (model-chosen tool calls) -> sufficiency
check -> bounded re-query -> context assembly -> grounded answer -> claim verification ->
(one repair round) -> final answer.

Control flow is owned by code; tool selection inside the research loop is owned by the model.
That split gives the model freedom where it adds value (which tool, what query, when to chain)
while budgets, ACLs, stop conditions and verification stay deterministic and testable.

``stream`` yields events as they happen (used for SSE); ``run`` drains it and returns the trace.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import structlog

from ara.accounting import Pricing, UsageMeter
from ara.adapters.api_registry import ApiRegistry
from ara.agent.evidence import EvidenceStore, assemble_context
from ara.agent.tools import ToolExecutor
from ara.agent.verification import NOT_FOUND_TEXT, finalize, merge_verdicts, precheck
from ara.domain import (
    ClaimVerdict,
    DraftAnswer,
    FinalAnswer,
    NumberedEvidence,
    Plan,
    Principal,
    RequeryInstruction,
    RunTrace,
    Sufficiency,
    ToolSpec,
    TraceEvent,
)
from ara.llm.errors import ModelError, ModelRefusal
from ara.observability import AGENT_STEPS, CLAIMS, REQUERIES, RUN_LATENCY, RUNS
from ara.ports import (
    Embedder,
    ReasoningModel,
    Reranker,
    ResearchSession,
    RunStore,
    VectorIndex,
    WebSearch,
)

log = structlog.get_logger(__name__)

REFUSAL_TEXT = "I can't help with this request."
ERROR_TEXT = "The assistant could not complete this request. Please try again."


@dataclass(frozen=True)
class Budgets:
    max_steps: int = 8
    max_tool_calls: int = 16
    max_requery_rounds: int = 2
    search_top_k: int = 5
    rerank_candidates: int = 20
    web_max_results: int = 5
    context_max_items: int = 12
    context_max_per_doc: int = 3
    rrf_k: int = 60


@dataclass
class _Run:
    trace: RunTrace
    meter: UsageMeter
    store: EvidenceStore
    executor: ToolExecutor
    started: float
    seq: int = 0

    def event(self, type_: str, data: dict[str, Any]) -> dict[str, Any]:
        self.seq += 1
        at_ms = int((time.perf_counter() - self.started) * 1000)
        self.trace.events.append(TraceEvent(seq=self.seq, type=type_, at_ms=at_ms, data=data))
        return {"type": type_, "run_id": self.trace.run_id, "seq": self.seq, "at_ms": at_ms, "data": data}


class AgentOrchestrator:
    def __init__(
        self,
        model: ReasoningModel,
        index: VectorIndex,
        embedder: Embedder,
        web: WebSearch,
        registry: ApiRegistry,
        tool_specs: list[ToolSpec],
        runs: RunStore,
        pricing: Pricing,
        budgets: Budgets,
        reranker: Reranker | None = None,
    ) -> None:
        self._model, self._index, self._embedder = model, index, embedder
        self._web, self._registry, self._specs = web, registry, tool_specs
        self._runs, self._pricing, self._b = runs, pricing, budgets
        self._reranker = reranker

    # ------------------------------------------------------------------ public API

    async def run(self, question: str, principal: Principal) -> RunTrace:
        run_id = ""
        async for ev in self.stream(question, principal):
            run_id = ev["run_id"]
        trace = await self._runs.get(run_id)
        assert trace is not None
        return trace

    async def stream(self, question: str, principal: Principal) -> AsyncIterator[dict[str, Any]]:
        run = self._new_run(question, principal)
        yield run.event("run_started", {"question": question, "user_id": principal.user_id,
                                        "model": self._model.name})
        await self._runs.save(run.trace)
        final: FinalAnswer
        try:
            plan = await self._model.plan(question, run.meter)
            run.trace.plan = plan
            yield run.event("plan", plan.model_dump())
            session = self._model.research(question, plan, self._specs)

            # Phase 1: research until the evidence is sufficient or a budget runs out.
            while True:
                async for ev in self._research(run, session):
                    yield ev
                context = self._assemble(run)
                suff = await self._assess(run, question, plan, context)
                yield run.event("sufficiency", suff.model_dump())
                if suff.sufficient:
                    run.trace.stop_reason = "sufficient"
                    break
                if not self._can_requery(run):
                    run.trace.stop_reason = run.trace.stop_reason or "requery_limit"
                    break
                instr = RequeryInstruction(
                    reason="insufficient_evidence",
                    queries=suff.follow_up_queries,
                    missing_sub_questions=[q.question for q in plan.sub_questions if q.id in suff.missing],
                )
                yield self._requery(run, session, instr)

            # Phase 2: answer, verify, and repair unsupported claims once.
            repaired = False
            while True:
                context = self._assemble(run)
                run.trace.context_ids = [ne.evidence.id for ne in context]
                if not context:
                    final = FinalAnswer(text=NOT_FOUND_TEXT, outcome="not_found",
                                        not_found=[q.question for q in plan.sub_questions])
                    break
                draft = await self._model.compose(question, plan, context, run.meter)
                yield run.event("draft", draft.model_dump())
                verdicts = await self._verify(run, question, draft, context)
                yield run.event("verification", {"verdicts": [v.model_dump() for v in verdicts]})
                unsupported = [draft.claims[v.claim_index].text for v in verdicts
                               if v.verdict == "unsupported"]
                if unsupported and not repaired and self._can_requery(run):
                    repaired = True
                    yield self._requery(run, session, RequeryInstruction(
                        reason="unsupported_claims", claims=unsupported))
                    async for ev in self._research(run, session):
                        yield ev
                    continue
                final = finalize(draft, verdicts, context)
                break
        except ModelRefusal as exc:
            log.info("run_refused", run_id=run.trace.run_id, category=exc.category)
            run.trace.stop_reason = "refusal"
            final = FinalAnswer(text=REFUSAL_TEXT, outcome="refused")
        except ModelError as exc:
            log.warning("run_model_error", run_id=run.trace.run_id, error=str(exc))
            run.trace.stop_reason = "model_error"
            final = FinalAnswer(text=ERROR_TEXT, outcome="error")

        self._close(run, final)
        await self._runs.save(run.trace)
        yield run.event("answer", final.model_dump())
        yield run.event("done", {"outcome": final.outcome, "steps": run.trace.steps_used,
                                 "requery_rounds": run.trace.requery_rounds,
                                 "cost_usd": run.trace.usage.cost_usd,
                                 "duration_ms": run.trace.duration_ms})
        # Persist the trailing events too, so GET /v1/runs/{id} shows the complete timeline.
        await self._runs.save(run.trace)

    # ------------------------------------------------------------------ phases

    def _new_run(self, question: str, principal: Principal) -> _Run:
        trace = RunTrace(run_id=uuid.uuid4().hex, user_id=principal.user_id,
                         groups=sorted(principal.groups), question=question, model=self._model.name)
        meter = UsageMeter(self._pricing)
        store = EvidenceStore()
        executor = ToolExecutor(
            self._specs, self._index, self._embedder, self._web, self._registry, store, principal,
            meter, max_calls=self._b.max_tool_calls, default_top_k=self._b.search_top_k,
            web_max_results=self._b.web_max_results, reranker=self._reranker,
            rerank_candidates=self._b.rerank_candidates,
        )
        return _Run(trace=trace, meter=meter, store=store, executor=executor, started=time.perf_counter())

    async def _research(self, run: _Run, session: ResearchSession) -> AsyncIterator[dict[str, Any]]:
        """The model chooses tools until it stops calling them or the step budget is spent."""
        while run.trace.steps_used < self._b.max_steps:
            turn = await session.next_turn(run.meter)
            run.trace.steps_used += 1
            yield run.event("model_turn", {
                "step": run.trace.steps_used,
                "text": turn.text[:2000],
                "paused": turn.paused,
                "tool_calls": [c.model_dump() for c in turn.tool_calls],
            })
            if turn.paused:
                continue
            if not turn.tool_calls:
                return
            pairs = await run.executor.run_all(turn.tool_calls)
            for _, rec in pairs:
                yield run.event("tool_result", rec.model_dump())
            session.add_tool_results([result for result, _ in pairs])
        run.trace.stop_reason = "step_budget"
        yield run.event("budget_exhausted", {"steps": run.trace.steps_used})

    def _assemble(self, run: _Run) -> list[NumberedEvidence]:
        return assemble_context(run.store, self._b.context_max_items, self._b.context_max_per_doc,
                                self._b.rrf_k)

    async def _assess(self, run: _Run, question: str, plan: Plan,
                      context: list[NumberedEvidence]) -> Sufficiency:
        if not context:  # nothing to judge: skip the model call
            return Sufficiency(sufficient=False, missing=[q.id for q in plan.sub_questions],
                               follow_up_queries=[q.question for q in plan.sub_questions],
                               reason="no evidence retrieved")
        return await self._model.assess(question, plan, context, run.meter)

    def _can_requery(self, run: _Run) -> bool:
        return (run.trace.requery_rounds < self._b.max_requery_rounds
                and run.trace.steps_used < self._b.max_steps
                and run.executor.calls_made < self._b.max_tool_calls)

    def _requery(self, run: _Run, session: ResearchSession, instr: RequeryInstruction) -> dict[str, Any]:
        run.trace.requery_rounds += 1
        REQUERIES.labels(reason=instr.reason).inc()
        session.add_instruction(instr)
        return run.event("requery", {"round": run.trace.requery_rounds, **instr.model_dump()})

    async def _verify(self, run: _Run, question: str, draft: DraftAnswer,
                      context: list[NumberedEvidence]) -> list[ClaimVerdict]:
        pre = precheck(draft, context)
        to_check = [i for i in range(len(draft.claims)) if i not in pre]
        model_verdicts = (
            await self._model.verify(question, draft, context, to_check, run.meter) if to_check else []
        )
        verdicts = merge_verdicts(draft, pre, model_verdicts)
        for v in verdicts:
            CLAIMS.labels(verdict=v.verdict).inc()
        run.trace.verdicts = verdicts
        return verdicts

    def _close(self, run: _Run, final: FinalAnswer) -> None:
        t = run.trace
        t.final = final
        t.status = "done"
        t.tool_calls = list(run.executor.records)
        t.retrieved_ids = [e.id for e in run.store.all()]
        t.usage = run.meter.summary()
        t.duration_ms = int((time.perf_counter() - run.started) * 1000)
        RUNS.labels(outcome=final.outcome).inc()
        RUN_LATENCY.observe(t.duration_ms / 1000)
        AGENT_STEPS.observe(t.steps_used)
