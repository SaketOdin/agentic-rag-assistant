"""A deterministic, rule-based stand-in for Claude, used in CI, tests and offline demos.

It implements the same ``ReasoningModel`` port and drives the *real* orchestrator, tools,
index, ACL filtering, context assembly, citation mapping and verification code. Its
"reasoning" is deliberately simple and transparent:

* plan: split multi-part questions, resolve "their/his/her" to the previous sub-question's
  subject, route each part to tools with keyword rules;
* research: issue the planned calls in parallel, then chain a directory lookup when a person's
  name turns up in retrieved text; on a re-query instruction, search the suggested queries;
* assess / compose: a passage covers a sub-question when it contains the question's key terms
  (identifiers, proper nouns) and enough of its content words; answers are *extractive* (the
  best sentence, cited);
* verify: lexical support of each claim by the evidence it cites.

It never calls the network and records zero tokens. It is not a quality benchmark for a real
model - the eval's ``--live`` mode is.
"""

from __future__ import annotations

import itertools
import re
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
    ToolName,
    ToolResult,
    ToolSpec,
)
from ara.text import content_terms, key_terms, sentences

TICKET = re.compile(r"\b(?:INC|IT|SEC)-\d+\b")
PERSON_INFO = re.compile(r"\b(email|phone|office|manager of|reports? to)\b", re.I)
WEB_CUES = re.compile(
    r"\b(latest|currently|today|this week|news|status page|announce[ds]?|release[ds]?|public)\b", re.I
)
NAME = re.compile(r"(?<![.!?:]\s)(?<!^)\b([A-Z][a-z]{2,} [A-Z][a-z]{2,})\b")
NOT_NAMES = frozenset({"Payments", "Engineering", "Security", "Incident", "Commander", "Manager",
                       "Policy", "Runbook", "Enterprise", "Edge", "Vault", "Project", "Acme"})
QWORDS = r"(?:what|who|how|when|where|which|is|are|does|do|did|was|can)"
_SPLIT_SENTENCE = re.compile(r"\?\s+(?:[Aa]lso,?\s+(?=[A-Za-z])|(?=[A-Z]))")
_SPLIT_AND = re.compile(rf",\s+and\s+(?={QWORDS}\b)", re.I)
_PRONOUN = re.compile(r"\b(their|his|her)\b", re.I)
_SUBJECT = re.compile(r"^(?:who|what|which)\s+(?:is|are|was|were)\s+", re.I)
_TAGS = re.compile(r"<[^>]+>")
_HEADING_PREFIX = re.compile(r"^[A-Z][A-Za-z \-]{0,40}:\s+(?=[A-Z0-9])")

SYNONYMS = {
    "pto": "annual leave vacation days",
    "vacation": "annual leave",
    "wfh": "remote work",
    "remotely": "remote work",
    "hotel": "accommodation lodging",
    "sla": "uptime service level",
}

FILLER = frozenset({"long", "last", "according", "mean", "exist", "quickly", "use"})
_HOW_LONG = re.compile(r"\bhow long\b", re.I)
_HOW_MANY = re.compile(r"\bhow (?:many|much)\b", re.I)
_DURATION = re.compile(r"\b\d+(?:\.\d+)?\s*(?:minutes?|hours?|days?|weeks?|months?|years?)\b", re.I)

COVERAGE = 0.5
SUPPORT = 0.8


# ------------------------------------------------------------------------- shared rules


def split_question(question: str) -> list[str]:
    parts: list[str] = []
    for piece in _SPLIT_SENTENCE.split(question.strip()):
        parts.extend(_SPLIT_AND.split(piece))
    out = []
    for p in parts:
        p = p.strip().rstrip("?").strip()
        if p:
            out.append(p[0].upper() + p[1:] + "?")
    return out or [question]


def find_name(text: str) -> str | None:
    for m in NAME.finditer(text):
        first, last = m.group(1).split()
        if first not in NOT_NAMES and last not in NOT_NAMES:
            return m.group(1)
    return None


def route(question: str) -> list[ToolName]:
    tools: list[ToolName] = []
    if TICKET.search(question):
        tools.append("call_api")
    if PERSON_INFO.search(question):
        if find_name(question) is None:
            tools.append("vector_search")  # find who it is first, then look them up
        if "call_api" not in tools:
            tools.append("call_api")
    if WEB_CUES.search(question):
        tools.append("web_search")
    return tools or ["vector_search"]


def required_terms(question: str) -> set[str]:
    keys = key_terms(question)
    m = PERSON_INFO.search(question)
    if m:
        keys |= content_terms(m.group(1))
    return keys


def answer_type_ok(question: str, sentence: str) -> bool:
    """'How long' needs a duration, 'how many/much' needs a number."""
    if _HOW_LONG.search(question):
        return bool(_DURATION.search(sentence))
    if _HOW_MANY.search(question):
        return bool(re.search(r"\d", sentence))
    return True


def question_terms(question: str) -> set[str]:
    return content_terms(question) - FILLER


def best_sentence(question: str, context: list[NumberedEvidence]) -> tuple[float, int, str]:
    """Best (score, evidence number, sentence). The passage must contain the question's key
    terms; the score blends passage-level and sentence-level term overlap."""
    terms, required = question_terms(question), required_terms(question)
    best = (0.0, 0, "")
    if not terms:
        return best
    for ne in context:
        pterms = content_terms(f"{ne.evidence.title} {ne.evidence.text}")
        if not required <= pterms:
            continue
        p_overlap = len(terms & pterms) / len(terms)
        for raw in sentences(ne.evidence.text):
            s = _HEADING_PREFIX.sub("", raw)  # chunks carry "Section: " prefixes
            if not answer_type_ok(question, s):
                continue
            score = 0.5 * (p_overlap + len(terms & content_terms(s)) / len(terms))
            if score > best[0]:
                best = (score, ne.n, s)
    return best


def expand_query(question: str) -> str:
    extra = [syn for word, syn in SYNONYMS.items() if word in content_terms(question)]
    base = " ".join(sorted(content_terms(question)))
    return f"{base} {' '.join(extra)}".strip()


# ------------------------------------------------------------------------- the model


class HeuristicFakeModel:
    name = "fake-heuristic"

    async def plan(self, question: str, meter: UsageMeter) -> Plan:
        meter.record("plan", TokenUsage(calls=1))
        subqs: list[SubQuestion] = []
        subject: str | None = None
        for i, part in enumerate(split_question(question), start=1):
            if subject and _PRONOUN.search(part):
                part = _PRONOUN.sub(f"{subject}'s", part, count=1)
            subqs.append(SubQuestion(id=f"q{i}", question=part, tools=route(part)))
            subject = _SUBJECT.sub("", part).rstrip("?")
        return Plan(sub_questions=subqs, rationale="rule-based decomposition and routing")

    def research(self, question: str, plan: Plan, tools: list[ToolSpec]) -> FakeResearchSession:
        return FakeResearchSession(plan)

    async def assess(
        self, question: str, plan: Plan, context: list[NumberedEvidence], meter: UsageMeter
    ) -> Sufficiency:
        meter.record("assess", TokenUsage(calls=1))
        missing = [sq for sq in plan.sub_questions if best_sentence(sq.question, context)[0] < COVERAGE]
        return Sufficiency(
            sufficient=not missing,
            missing=[sq.id for sq in missing],
            follow_up_queries=[expand_query(sq.question) for sq in missing],
            reason="all sub-questions covered" if not missing else "some sub-questions lack evidence",
        )

    async def compose(
        self, question: str, plan: Plan, context: list[NumberedEvidence], meter: UsageMeter
    ) -> DraftAnswer:
        meter.record("compose", TokenUsage(calls=1))
        claims: list[Claim] = []
        not_found: list[str] = []
        for sq in plan.sub_questions:
            score, n, sentence = best_sentence(sq.question, context)
            if score < COVERAGE:
                not_found.append(sq.question)
                continue
            existing = next((c for c in claims if c.text == sentence), None)
            if existing is None:
                claims.append(Claim(text=sentence, citations=[n]))
            elif n not in existing.citations:
                existing.citations.append(n)
        return DraftAnswer(claims=claims, not_found=not_found)

    async def verify(
        self,
        question: str,
        draft: DraftAnswer,
        context: list[NumberedEvidence],
        claim_indexes: list[int],
        meter: UsageMeter,
    ) -> list[ClaimVerdict]:
        meter.record("verify", TokenUsage(calls=1))
        by_n = {ne.n: ne.evidence.text for ne in context}
        out = []
        for i in claim_indexes:
            claim = draft.claims[i]
            cited = " ".join(by_n.get(n, "") for n in claim.citations)
            terms = content_terms(claim.text)
            support = len(terms & content_terms(cited)) / len(terms) if terms else 0.0
            ok = support >= SUPPORT
            out.append(ClaimVerdict(
                claim_index=i, verdict="supported" if ok else "unsupported",
                reason=f"lexical support {support:.2f}",
            ))
        return out


class FakeResearchSession:
    def __init__(self, plan: Plan) -> None:
        self._plan = plan
        self._ids = itertools.count(1)
        self._started = False
        self._dependent: list[SubQuestion] = []
        self._instructions: list[RequeryInstruction] = []
        self._results: list[str] = []

    def _call(self, name: str, args: dict[str, Any]) -> ToolCall:
        return ToolCall(id=f"fake_{next(self._ids)}", name=name, input=args)

    def _api_call(self, question: str) -> ToolCall | None:
        ticket = TICKET.search(question)
        if ticket:
            return self._call("call_api", {"function": "get_ticket_status",
                                           "arguments": {"ticket_id": ticket.group()}})
        name = find_name(question)
        if name:
            return self._call("call_api", {"function": "lookup_employee", "arguments": {"name": name}})
        return None

    def _name_from_results(self, question: str) -> str | None:
        """Pick a person's name from the retrieved sentence that best matches the question."""
        q = content_terms(question)
        best: tuple[int, str | None] = (0, None)
        for content in self._results:
            for s in sentences(_TAGS.sub(" ", content)):
                name = find_name(s)
                score = len(q & content_terms(s))
                if name and score > best[0]:
                    best = (score, name)
        return best[1]

    async def next_turn(self, meter: UsageMeter) -> ModelTurn:
        meter.record("research", TokenUsage(calls=1))
        if self._instructions:
            instr = self._instructions.pop(0)
            calls = []
            for q in instr.queries or instr.claims:
                calls.append(self._call("vector_search", {"query": q, "top_k": 5}))
                if WEB_CUES.search(q):
                    calls.append(self._call("web_search", {"query": q}))
            self._dependent.extend(
                sq for sq in self._plan.sub_questions
                if sq.question in instr.missing_sub_questions and PERSON_INFO.search(sq.question)
            )
            return ModelTurn(text="Evidence was weak; searching again.", tool_calls=calls)
        if not self._started:
            self._started = True
            calls = []
            for sq in self._plan.sub_questions:
                for tool in sq.tools:
                    if tool == "vector_search":
                        calls.append(self._call("vector_search", {"query": sq.question, "top_k": 5}))
                    elif tool == "web_search":
                        calls.append(self._call("web_search", {"query": sq.question}))
                    else:
                        api = self._api_call(sq.question)
                        if api is not None:
                            calls.append(api)
                        else:
                            self._dependent.append(sq)
            return ModelTurn(text="Searching per plan.", tool_calls=calls)
        if self._dependent:
            calls = []
            for sq in self._dependent:
                name = self._name_from_results(sq.question)
                if name:
                    calls.append(self._call("call_api", {"function": "lookup_employee",
                                                         "arguments": {"name": name}}))
            self._dependent = []
            if calls:
                return ModelTurn(text="Looking up the person found in the documents.", tool_calls=calls)
        return ModelTurn(text="Research complete.")

    def add_tool_results(self, results: list[ToolResult]) -> None:
        self._results.extend(r.content for r in results if not r.is_error)

    def add_instruction(self, instruction: RequeryInstruction) -> None:
        self._instructions.append(instruction)
