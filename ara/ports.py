"""Ports (hexagonal architecture). The agent core depends only on these protocols;
adapters in ``ara.adapters`` and ``ara.llm`` implement them."""

from __future__ import annotations

from typing import Protocol

from ara.accounting import UsageMeter
from ara.domain import (
    Chunk,
    ClaimVerdict,
    DraftAnswer,
    Evidence,
    ModelTurn,
    NumberedEvidence,
    Plan,
    RequeryInstruction,
    RunTrace,
    Sufficiency,
    ToolResult,
    ToolSpec,
    WebResult,
)


class Embedder(Protocol):
    dim: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


class VectorIndex(Protocol):
    """Chunk store with hybrid (keyword + vector) search and document-level ACLs."""

    async def start(self) -> None: ...
    async def close(self) -> None: ...
    async def ping(self) -> bool: ...
    async def count(self) -> int: ...
    async def replace_document(self, doc_id: str, chunks: list[Chunk]) -> None: ...
    async def search(
        self, query: str, embedding: list[float], groups: frozenset[str], k: int
    ) -> list[tuple[Chunk, float]]:
        """Return up to k chunks the groups may read, best first, scores in 0..1."""
        ...


class WebSearch(Protocol):
    async def search(self, query: str, max_results: int, meter: UsageMeter) -> list[WebResult]: ...


class ResearchSession(Protocol):
    """A stateful tool-use conversation in which the model chooses its own tool calls."""

    async def next_turn(self, meter: UsageMeter) -> ModelTurn: ...
    def add_tool_results(self, results: list[ToolResult]) -> None: ...
    def add_instruction(self, instruction: RequeryInstruction) -> None: ...


class ReasoningModel(Protocol):
    name: str

    async def plan(self, question: str, meter: UsageMeter) -> Plan: ...

    def research(self, question: str, plan: Plan, tools: list[ToolSpec]) -> ResearchSession: ...

    async def assess(
        self, question: str, plan: Plan, context: list[NumberedEvidence], meter: UsageMeter
    ) -> Sufficiency: ...

    async def compose(
        self, question: str, plan: Plan, context: list[NumberedEvidence], meter: UsageMeter
    ) -> DraftAnswer: ...

    async def verify(
        self,
        question: str,
        draft: DraftAnswer,
        context: list[NumberedEvidence],
        claim_indexes: list[int],
        meter: UsageMeter,
    ) -> list[ClaimVerdict]: ...


class RunStore(Protocol):
    async def save(self, trace: RunTrace) -> None: ...
    async def get(self, run_id: str) -> RunTrace | None: ...


__all__ = [
    "Embedder",
    "Evidence",
    "ReasoningModel",
    "ResearchSession",
    "RunStore",
    "VectorIndex",
    "WebSearch",
]
