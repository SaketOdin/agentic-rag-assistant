"""Ports (hexagonal architecture). The agent core depends only on these protocols;
adapters in ``ara.adapters`` and ``ara.llm`` implement them."""

from __future__ import annotations

from typing import Protocol

from ara.accounting import UsageMeter
from ara.domain import (
    Chunk,
    ClaimVerdict,
    DocumentInfo,
    DraftAnswer,
    Evidence,
    Feedback,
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
    name: str  # changes when the vectors would, so documents are embedded again

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


class VectorIndex(Protocol):
    """Chunk store with hybrid (keyword + vector) search and document-level ACLs."""

    async def start(self) -> None: ...
    async def close(self) -> None: ...
    async def ping(self) -> bool: ...
    async def count(self) -> int: ...
    async def get_document(self, doc_id: str) -> DocumentInfo | None: ...
    async def list_documents(self, groups: frozenset[str] | None) -> list[DocumentInfo]:
        """Documents the groups may read; ``None`` lists all of them."""
        ...

    async def save_document(self, info: DocumentInfo, chunks: list[Chunk]) -> None:
        """Replace the document and its chunks in one step. Raises ``DocumentConflict`` unless
        the stored version is exactly the one before ``info.version``."""
        ...

    async def delete_document(self, doc_id: str) -> bool: ...
    async def search(
        self, query: str, embedding: list[float], groups: frozenset[str], k: int
    ) -> list[tuple[Chunk, float]]:
        """Return up to k chunks the groups may read, best first, scores in 0..1."""
        ...


class Reranker(Protocol):
    async def score(self, query: str, texts: list[str]) -> list[float]:
        """One score per text; higher is better. Only the order matters."""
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
    async def set_feedback(self, run_id: str, feedback: Feedback) -> None: ...


__all__ = [
    "Embedder",
    "Evidence",
    "ReasoningModel",
    "Reranker",
    "ResearchSession",
    "RunStore",
    "VectorIndex",
    "WebSearch",
]
